package collect

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestArtifactsListReturnsFilesAndArtifactsWithBothSizeFields(t *testing.T) {
	var gotAuth, gotPath, gotMethod string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotPath = r.URL.Path
		gotMethod = r.Method
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{
			"schema": "postgres-ai/mon-artifacts/v1",
			"uploaded_at": "2026-12-15T10:00:00Z",
			"files": [
				{"path":"cpu.svg","bytes":42,"sha256":"abc","content_type":"image/svg+xml","kind":"flamegraph"}
			]
		}`))
	}))
	defer srv.Close()

	c := NewClient(srv.URL, "secret-tok", 5*time.Second)
	out, err := Run(context.Background(), c, KindArtifactsList, []byte(`{}`), time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if out.Status != OutcomeOK {
		t.Fatalf("status = %q", out.Status)
	}
	if gotMethod != http.MethodGet || gotPath != "/artifacts" || gotAuth != "Bearer secret-tok" {
		t.Fatalf("unexpected request: %s %s auth=%q", gotMethod, gotPath, gotAuth)
	}
	res := out.Payload.(ArtifactsListResult)
	if res.Schema != "postgres-ai/mon-artifacts/v1" || res.UploadedAt != "2026-12-15T10:00:00Z" {
		t.Fatalf("unexpected manifest header: %+v", res)
	}
	if len(res.Files) != 1 {
		t.Fatalf("files=%d, want 1", len(res.Files))
	}
	if res.Files[0].Bytes != 42 || res.Files[0].SizeBytes != 42 {
		t.Fatalf("size fields mismatch: %+v", res.Files[0])
	}
	raw, _ := json.Marshal(res)
	var wire map[string]any
	if err := json.Unmarshal(raw, &wire); err != nil {
		t.Fatal(err)
	}
	if _, dup := wire["artifacts"]; dup {
		t.Fatalf("unexpected duplicate 'artifacts' key in %s", raw)
	}
}

func TestArtifactOverTheResultBudgetIsCompressed(t *testing.T) {
	// ~800 KB of markup, over the budget as the request escapes it: compressed.
	svg := strings.Repeat("<g><title>f &lt;1%&gt;</title></g>\n", 800_000/35)
	// Under the raw cap, but every quote is stored as two bytes: compressed.
	quotes := strings.Repeat(`"`, 900_000)
	// Does not fit even compressed.
	noise := make([]byte, 900_000)
	rand.New(rand.NewSource(1)).Read(noise)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/artifacts/cpu.svg":
			w.Header().Set("Content-Type", "image/svg+xml")
			w.Write([]byte(svg))
		case "/artifacts/q.log":
			w.Write([]byte(quotes))
		case "/artifacts/noise.bin":
			w.Write(noise)
		case "/artifacts":
			w.WriteHeader(http.StatusRequestEntityTooLarge)
		}
	}))
	defer srv.Close()
	c := NewClient(srv.URL, "tok", 5*time.Second)

	for path, want := range map[string]string{"cpu.svg": svg, "q.log": quotes} {
		out, err := Run(context.Background(), c, KindArtifactGet, []byte(`{"path":"`+path+`"}`), time.Now())
		if err != nil {
			t.Fatal(err)
		}
		packed := out.Payload.(ArtifactGetResult)
		raw, _ := base64.StdEncoding.DecodeString(packed.Content)
		zr, err := gzip.NewReader(bytes.NewReader(raw))
		if err != nil {
			t.Fatal(err)
		}
		plain, err := io.ReadAll(zr)
		if err != nil || string(plain) != want || packed.Encoding != "gzip+base64" || packed.Bytes != int64(len(want)) {
			t.Fatalf("%s: err %v, encoding %q, bytes %d", path, err, packed.Encoding, packed.Bytes)
		}
		if b, _ := json.Marshal(packed); len(b) > maxArtifactResultBytes {
			t.Fatalf("%s: the result is sent as %d bytes", path, len(b))
		}
	}

	var ue *UpstreamError
	_, err := Run(context.Background(), c, KindArtifactGet, []byte(`{"path":"noise.bin"}`), time.Now())
	if !errors.Is(err, ErrArtifactTooLarge) || !errors.As(err, &ue) || ue.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("err = %v, want a 413 marked ErrArtifactTooLarge", err)
	}
	_, err = Run(context.Background(), c, KindArtifactsList, []byte(`{}`), time.Now())
	if !errors.Is(err, ErrArtifactListTooLarge) {
		t.Fatalf("err = %v, want ErrArtifactListTooLarge", err)
	}
}

func TestArtifactGetEncodesQueryAndFragmentCharacters(t *testing.T) {
	var got string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.URL.Path + "|" + r.URL.RawQuery
	}))
	defer srv.Close()
	c := NewClient(srv.URL, "tok", 5*time.Second)
	for _, path := range []string{"run?x=1.log", "sub/run#2.log", "50%.log"} {
		if _, err := Run(context.Background(), c, KindArtifactGet, []byte(`{"path":"`+path+`"}`), time.Now()); err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		if got != "/artifacts/"+path+"|" {
			t.Fatalf("%s: the store saw %q", path, got)
		}
	}
}

func TestArtifactGetReturnsContentAndEnforcesCapAndValidation(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/artifacts/nested/cpu.svg":
			w.Header().Set("Content-Type", "image/svg+xml")
			w.Write([]byte("<svg>ok</svg>"))
		case "/artifacts/bin.dat":
			w.Header().Set("Content-Type", "application/octet-stream")
			w.Write([]byte{0xff, 0xfe, 0x00, 0x01})
		case "/artifacts/nul.log":
			w.Header().Set("Content-Type", "text/plain")
			w.Write([]byte("hello\x00world"))
		case "/artifacts/huge.log":
			w.Header().Set("Content-Type", "text/plain")
			w.Write([]byte(strings.Repeat("a", maxArtifactBytes+10)))
		case "/artifacts/missing.svg":
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusNotFound)
			w.Write([]byte(`{"error":{"type":"not_found","message":"artifact not found: missing.svg"}}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	c := NewClient(srv.URL, "tok", 5*time.Second)

	// Text/SVG artifact.
	out, err := Run(context.Background(), c, KindArtifactGet, []byte(`{"path":"nested/cpu.svg"}`), time.Now())
	if err != nil {
		t.Fatal(err)
	}
	res := out.Payload.(ArtifactGetResult)
	if res.Path != "nested/cpu.svg" || res.Content != "<svg>ok</svg>" || res.ContentType != "image/svg+xml" || res.Bytes != 13 || res.SizeBytes != 13 || res.Encoding != "" {
		t.Fatalf("unexpected artifact result: %+v", res)
	}

	// Non-UTF-8 binary artifact is base64-encoded.
	out, err = Run(context.Background(), c, KindArtifactGet, []byte(`{"path":"bin.dat"}`), time.Now())
	if err != nil {
		t.Fatal(err)
	}
	binRes := out.Payload.(ArtifactGetResult)
	wantB64 := base64.StdEncoding.EncodeToString([]byte{0xff, 0xfe, 0x00, 0x01})
	if binRes.Encoding != "base64" || binRes.Content != wantB64 || binRes.Bytes != 4 || binRes.SizeBytes != 4 {
		t.Fatalf("unexpected binary result: %+v", binRes)
	}

	// Valid UTF-8 containing a NUL byte is also base64-encoded so Postgres JSONB accepts it.
	out, err = Run(context.Background(), c, KindArtifactGet, []byte(`{"path":"nul.log"}`), time.Now())
	if err != nil {
		t.Fatal(err)
	}
	nulRes := out.Payload.(ArtifactGetResult)
	wantNulB64 := base64.StdEncoding.EncodeToString([]byte("hello\x00world"))
	if nulRes.Encoding != "base64" || nulRes.Content != wantNulB64 || nulRes.Bytes != 11 || nulRes.SizeBytes != 11 {
		t.Fatalf("unexpected NUL-byte UTF-8 result: %+v", nulRes)
	}

	// Over the 10 MiB file cap -> 413 UpstreamError (non-retryable).
	_, err = Run(context.Background(), c, KindArtifactGet, []byte(`{"path":"huge.log"}`), time.Now())
	var ue *UpstreamError
	if !errors.As(err, &ue) || ue.StatusCode != http.StatusRequestEntityTooLarge || ue.Retryable() {
		t.Fatalf("expected non-retryable 413 UpstreamError, got %v", err)
	}

	// Missing artifact -> 404 UpstreamError (non-retryable).
	_, err = Run(context.Background(), c, KindArtifactGet, []byte(`{"path":"missing.svg"}`), time.Now())
	if !errors.As(err, &ue) || ue.StatusCode != http.StatusNotFound || ue.Retryable() || !errors.Is(err, ErrArtifactNotFound) {
		t.Fatalf("expected non-retryable 404 UpstreamError, got %v", err)
	}

	// Invalid paths -> ErrInvalidArgs without hitting the store.
	for _, bad := range []string{
		`{}`,
		`{"path":""}`,
		`{"path":"../catalog.json"}`,
		`{"path":"/etc/passwd"}`,
		`{"path":"a/../b"}`,
		`{"path":"a\nb"}`,
		`{"path":"a\\b"}`,
		`not-json`,
	} {
		if _, err := Run(context.Background(), c, KindArtifactGet, []byte(bad), time.Now()); !errors.Is(err, ErrInvalidArgs) {
			t.Fatalf("%s: err = %v, want ErrInvalidArgs", bad, err)
		}
	}

	// Verify JSON wire keys match Console/CLI expectations.
	raw, _ := json.Marshal(res)
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"path", "content", "content_type", "bytes", "size_bytes"} {
		if _, ok := m[k]; !ok {
			t.Fatalf("missing JSON key %q in %s", k, raw)
		}
	}
}
