package collect

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"unicode/utf8"
)

// Job kinds for custom experiment artifacts served by pgai-mon.
const (
	KindArtifactsList = "artifacts_list"
	KindArtifactGet   = "artifact_get"
)

const (
	artifactsPath = "artifacts"
	// maxArtifactResultBytes stays under Postgres's 1 MiB JSONB octet_length(result::text) cap,
	// matching maxSQLResultBytes.
	maxArtifactResultBytes = maxSQLResultBytes
	// maxArtifactBytes is pgai-mon's own cap on one artifact (DEFAULT_MAX_BYTES).
	maxArtifactBytes = 10 << 20
)

// Artifact failures the runner words for the person who asked for the file. The
// UpstreamError stays in the chain, so retry decisions do not change.
var (
	ErrArtifactTooLarge     = errors.New("artifact is too large")
	ErrArtifactListTooLarge = errors.New("artifact list is too large")
	ErrArtifactNotFound     = errors.New("artifact not found")
)

// resultTextBound is an upper bound of octet_length(result::text) once the
// platform stores v, and of the request that submits it. It counts markup at the
// six bytes per `<`, `>` and `&` the request uses: a large SVG is compressed.
func resultTextBound(v any) (int, error) {
	encoded, err := json.Marshal(v)
	if err != nil {
		return 0, err
	}
	return jsonbTextBound(encoded), nil
}

// ArtifactItem is one file entry in the artifacts manifest. Both bytes and
// size_bytes are populated so Console and CLI consumers work seamlessly.
type ArtifactItem struct {
	Path        string `json:"path"`
	Bytes       int64  `json:"bytes"`
	SizeBytes   int64  `json:"size_bytes"`
	SHA256      string `json:"sha256,omitempty"`
	ContentType string `json:"content_type,omitempty"`
	Kind        string `json:"kind,omitempty"`
}

// ArtifactsListResult is the payload returned by an artifacts_list job.
type ArtifactsListResult struct {
	Schema     string         `json:"schema"`
	UploadedAt string         `json:"uploaded_at,omitempty"`
	Files      []ArtifactItem `json:"files"`
}

type artifactGetArgs struct {
	Path string `json:"path"`
}

// ArtifactGetResult is the payload returned by an artifact_get job.
type ArtifactGetResult struct {
	Path        string `json:"path"`
	Content     string `json:"content"`
	ContentType string `json:"content_type"`
	Bytes       int64  `json:"bytes"`
	SizeBytes   int64  `json:"size_bytes"`
	Encoding    string `json:"encoding,omitempty"`
}

// isPlainArtifactPath mirrors pgai-mon's catalog::plain_rel plus a control-character
// check so no job arg can escape /artifacts/<path>. `?` and `#` are fine:
// escapeArtifactPath encodes them.
func isPlainArtifactPath(rel string) bool {
	if rel == "" || !utf8.ValidString(rel) {
		return false
	}
	for _, seg := range strings.Split(rel, "/") {
		if seg == "" || seg == "." || seg == ".." {
			return false
		}
		for _, r := range seg {
			if r < 0x20 || r == 0x7f || r == '\\' || r == ':' || r == '\'' {
				return false
			}
		}
	}
	return true
}

func escapeArtifactPath(rel string) string {
	segs := strings.Split(rel, "/")
	for i, s := range segs {
		segs[i] = url.PathEscape(s)
	}
	return strings.Join(segs, "/")
}

func (c *Client) getArtifactsManifest(ctx context.Context) (*ArtifactsListResult, error) {
	endpoint := c.baseURL + "/" + artifactsPath
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, err
	}
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	req.Header.Set("Accept", "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	limited := &countingReader{r: io.LimitReader(resp.Body, c.maxRespBytes+1)}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		var body sqlError
		_ = json.NewDecoder(io.LimitReader(limited, maxErrorBodyBytes)).Decode(&body)
		return nil, &UpstreamError{
			StatusCode:   resp.StatusCode,
			Message:      fmt.Sprintf("metric store returned status %d", resp.StatusCode),
			StoreMessage: body.Error.Message,
			StoreType:    body.Error.Type,
		}
	}

	var raw struct {
		Schema     string         `json:"schema"`
		UploadedAt string         `json:"uploaded_at"`
		Files      []ArtifactItem `json:"files"`
	}
	if err := json.NewDecoder(limited).Decode(&raw); err != nil {
		if limited.n > c.maxRespBytes {
			return nil, &UpstreamError{
				StatusCode: http.StatusRequestEntityTooLarge,
				Message:    "artifacts manifest exceeded the size limit",
			}
		}
		return nil, &UpstreamError{StatusCode: http.StatusBadGateway, Message: "failed to parse artifacts manifest"}
	}

	items := make([]ArtifactItem, 0, len(raw.Files))
	for _, f := range raw.Files {
		sz := f.Bytes
		if sz == 0 && f.SizeBytes > 0 {
			sz = f.SizeBytes
		}
		items = append(items, ArtifactItem{
			Path:        f.Path,
			Bytes:       sz,
			SizeBytes:   sz,
			SHA256:      f.SHA256,
			ContentType: f.ContentType,
			Kind:        f.Kind,
		})
	}
	return &ArtifactsListResult{
		Schema:     raw.Schema,
		UploadedAt: raw.UploadedAt,
		Files:      items,
	}, nil
}

func (c *Client) getArtifactBytes(ctx context.Context, relPath string, maxBytes int64) ([]byte, string, error) {
	endpoint := c.baseURL + "/" + artifactsPath + "/" + escapeArtifactPath(relPath)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, "", err
	}
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		var body sqlError
		_ = json.NewDecoder(io.LimitReader(resp.Body, maxErrorBodyBytes)).Decode(&body)
		return nil, "", &UpstreamError{
			StatusCode:   resp.StatusCode,
			Message:      fmt.Sprintf("metric store returned status %d", resp.StatusCode),
			StoreMessage: body.Error.Message,
			StoreType:    body.Error.Type,
		}
	}

	data, err := io.ReadAll(io.LimitReader(resp.Body, maxBytes+1))
	if err != nil {
		return nil, "", err
	}
	if int64(len(data)) > maxBytes {
		return nil, "", &UpstreamError{
			StatusCode: http.StatusRequestEntityTooLarge,
			Message:    fmt.Sprintf("artifact %q exceeded the %d-byte job payload limit", relPath, maxBytes),
			StoreType:  "result_too_large",
		}
	}
	ct := resp.Header.Get("Content-Type")
	if ct == "" {
		ct = "application/octet-stream"
	}
	return data, ct, nil
}

// artifactError marks a 413 with tooLarge and returns any other error as is.
func artifactError(err, tooLarge error) error {
	var ue *UpstreamError
	if errors.As(err, &ue) && ue.StatusCode == http.StatusRequestEntityTooLarge {
		return fmt.Errorf("%w: %w", tooLarge, err)
	}
	return err
}

func runArtifactsList(ctx context.Context, c *Client, args []byte) (Outcome, error) {
	if len(args) > 0 {
		var obj map[string]any
		if err := json.Unmarshal(args, &obj); err != nil {
			return Outcome{}, fmt.Errorf("%w: args did not decode", ErrInvalidArgs)
		}
	}
	res, err := c.getArtifactsManifest(ctx)
	if err != nil {
		return Outcome{}, artifactError(err, ErrArtifactListTooLarge)
	}
	size, err := resultTextBound(res)
	if err != nil {
		return Outcome{}, err
	}
	if size > maxArtifactResultBytes {
		return Outcome{}, artifactError(&UpstreamError{
			StatusCode: http.StatusRequestEntityTooLarge,
			Message:    "artifacts manifest exceeded the 1 MiB job payload limit",
			StoreType:  "result_too_large",
		}, ErrArtifactListTooLarge)
	}
	return Outcome{Status: OutcomeOK, Payload: *res}, nil
}

func gzipBase64(data []byte) (string, error) {
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	if _, err := zw.Write(data); err != nil {
		return "", err
	}
	if err := zw.Close(); err != nil {
		return "", err
	}
	return base64.StdEncoding.EncodeToString(buf.Bytes()), nil
}

func runArtifactGet(ctx context.Context, c *Client, args []byte) (Outcome, error) {
	var a artifactGetArgs
	if err := json.Unmarshal(args, &a); err != nil {
		return Outcome{}, fmt.Errorf("%w: args did not decode", ErrInvalidArgs)
	}
	if !isPlainArtifactPath(a.Path) {
		return Outcome{}, fmt.Errorf("%w: path %q is not a plain relative artifact path", ErrInvalidArgs, a.Path)
	}
	data, contentType, err := c.getArtifactBytes(ctx, a.Path, maxArtifactBytes)
	if err != nil {
		var ue *UpstreamError
		if errors.As(err, &ue) && ue.StatusCode == http.StatusBadRequest {
			return Outcome{}, fmt.Errorf("%w: %w", ErrInvalidArgs, ue)
		}
		if errors.As(err, &ue) && ue.StatusCode == http.StatusNotFound {
			return Outcome{}, fmt.Errorf("%w: %w", ErrArtifactNotFound, ue)
		}
		return Outcome{}, artifactError(err, ErrArtifactTooLarge)
	}
	content := string(data)
	encoding := ""
	// PostgreSQL JSONB rejects NUL bytes (SQLSTATE 22P05) even in valid UTF-8,
	// so base64-encode both non-UTF-8 and NUL-containing payloads.
	if !utf8.Valid(data) || bytes.IndexByte(data, 0) >= 0 {
		content = base64.StdEncoding.EncodeToString(data)
		encoding = "base64"
	}
	res := ArtifactGetResult{
		Path:        a.Path,
		Content:     content,
		ContentType: contentType,
		Bytes:       int64(len(data)),
		SizeBytes:   int64(len(data)),
		Encoding:    encoding,
	}
	size, err := resultTextBound(res)
	if err != nil {
		return Outcome{}, err
	}
	if size > maxArtifactResultBytes {
		// Flamegraphs and logs of a few MB compress to a fraction of that.
		if res.Content, err = gzipBase64(data); err != nil {
			return Outcome{}, err
		}
		res.Encoding = "gzip+base64"
		if size, err = resultTextBound(res); err != nil {
			return Outcome{}, err
		}
	}
	if size > maxArtifactResultBytes {
		return Outcome{}, artifactError(&UpstreamError{
			StatusCode: http.StatusRequestEntityTooLarge,
			Message:    fmt.Sprintf("artifact %q exceeded the 1 MiB job payload limit", a.Path),
			StoreType:  "result_too_large",
		}, ErrArtifactTooLarge)
	}
	return Outcome{Status: OutcomeOK, Payload: res}, nil
}
