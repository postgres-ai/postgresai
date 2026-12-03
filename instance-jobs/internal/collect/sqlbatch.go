package collect

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"regexp"
	"strings"
	"unicode/utf8"
)

// KindSQLBatch runs several read-only SELECTs in one job: the panels of a
// dashboard screen in the Console. Each statement is answered on its own, in
// the order given, so one panel's failure never costs the others their answer.
//
// It exists for speed. An instance has one job in flight at a time, and every
// job pays a pickup and a result round trip; a screen of fifteen panels asked
// one job each waits for fifteen of those in a row.
//
// The statements are the platform's own (it fills stored dashboard SQL); like
// KindSQL, the box adds no SQL policy: the store runs each text only if it is a
// single read-only statement, under its own memory, time and row caps.
const KindSQLBatch = "sql_batch"

// maxBatchStatements bounds one batch. The Console asks what is on screen; more
// than this is a caller bug, refused as a whole.
const maxBatchStatements = 16

// batchIDPattern is the caller's name for one statement, echoed in its result.
var batchIDPattern = regexp.MustCompile(`^[A-Za-z0-9._:-]{1,64}$`)

// maxBatchErrorMessage bounds the store's words carried per failed statement.
const maxBatchErrorMessage = 300

// Per-statement outcomes.
const (
	BatchOK       = "ok"
	BatchError    = "error"
	BatchDeferred = "deferred" // not answered in this job: ask it again
)

type sqlBatchArgs struct {
	Statements []struct {
		ID    string `json:"id"`
		Query string `json:"query"`
	} `json:"statements"`
}

// SQLBatchResult is the submitted payload: one entry per statement, in the
// order asked, each naming its id.
type SQLBatchResult struct {
	Results []SQLBatchItem `json:"results"`
}

// SQLBatchItem is one statement's answer. For BatchOK it carries the rows the
// way a KindSQL result does; for BatchError the class (the store's own error
// type where it sent one: out_of_memory, result_too_large, timeout, ...) and
// the HTTP status; BatchDeferred carries nothing.
type SQLBatchItem struct {
	ID         string   `json:"id"`
	Outcome    string   `json:"outcome"`
	Columns    []string `json:"columns,omitempty"`
	Types      []string `json:"types,omitempty"`
	Rows       [][]any  `json:"rows,omitempty"`
	Truncated  bool     `json:"truncated,omitempty"`
	ErrorClass string   `json:"error_class,omitempty"`
	Status     int      `json:"status,omitempty"`
	Message    string   `json:"message,omitempty"`
}

// runSQLBatch answers one sql_batch job.
//
// The whole batch shares maxSQLResultBytes (the platform's 1 MiB cap is per
// job). A statement whose rows no longer fit what is left is answered
// BatchDeferred rather than cut, so the caller asks it again in its next job and
// gets it whole -- unless it is the first answer of the batch, which is then cut
// and marked truncated exactly as a lone KindSQL would be: asking it again
// would not make it smaller. Once the job's context is done, every statement
// not yet run is deferred.
//
// Only malformed args fail the job. A store failure is that statement's answer,
// never retried here: the runner's whole-job retry would re-run the statements
// that already succeeded.
func runSQLBatch(ctx context.Context, c *Client, args []byte) (Outcome, error) {
	var a sqlBatchArgs
	if err := json.Unmarshal(args, &a); err != nil {
		return Outcome{}, fmt.Errorf("%w: args did not decode", ErrInvalidArgs)
	}
	n := len(a.Statements)
	if n == 0 || n > maxBatchStatements {
		return Outcome{}, fmt.Errorf("%w: statements must hold 1 to %d entries", ErrInvalidArgs, maxBatchStatements)
	}
	seen := make(map[string]bool, n)
	for _, s := range a.Statements {
		if !batchIDPattern.MatchString(s.ID) || seen[s.ID] {
			return Outcome{}, fmt.Errorf("%w: every statement needs a unique id of 1-64 letters, digits or ._:-", ErrInvalidArgs)
		}
		seen[s.ID] = true
		if strings.TrimSpace(s.Query) == "" || len(s.Query) > maxSQLQueryBytes || !utf8.ValidString(s.Query) {
			return Outcome{}, fmt.Errorf("%w: statement %s is not valid UTF-8 of 1 to %d bytes", ErrInvalidArgs, s.ID, maxSQLQueryBytes)
		}
	}

	out := SQLBatchResult{Results: make([]SQLBatchItem, 0, n)}
	// What the envelope costs before any statement: {"results": []} plus, per
	// entry, its id/outcome keys and the ", " between entries. Counted as the
	// entries are added; the bound overcounts, never under.
	used := jsonbTextBound([]byte(`{"results":[]}`))
	answered := 0
	for _, s := range a.Statements {
		if ctx.Err() != nil {
			out.Results = append(out.Results, SQLBatchItem{ID: s.ID, Outcome: BatchDeferred})
			continue
		}
		res, err := c.postSQL(ctx, s.Query)
		var item SQLBatchItem
		if err != nil {
			if ctx.Err() != nil {
				// The job ran out of time mid-statement: not this statement's fault.
				item = SQLBatchItem{ID: s.ID, Outcome: BatchDeferred}
			} else {
				item = batchError(s.ID, err)
			}
		} else {
			left := maxSQLResultBytes - used - batchItemOverhead(s.ID)
			r, fits := buildSQLResultWithin(res, left)
			switch {
			case fits || answered == 0:
				item = SQLBatchItem{ID: s.ID, Outcome: BatchOK, Columns: r.Columns, Types: r.Types, Rows: r.Rows, Truncated: r.Truncated}
				if item.Rows == nil {
					item.Rows = [][]any{}
				}
			default:
				item = SQLBatchItem{ID: s.ID, Outcome: BatchDeferred}
			}
		}
		size := batchItemBound(item)
		if item.Outcome != BatchDeferred && used+size > maxSQLResultBytes {
			// An error entry is small, but a nearly full batch still must not
			// overflow: defer it with the rest.
			item = SQLBatchItem{ID: s.ID, Outcome: BatchDeferred}
			size = batchItemBound(item)
		}
		if item.Outcome == BatchOK {
			answered++
		}
		used += size
		out.Results = append(out.Results, item)
	}
	return Outcome{Status: OutcomeOK, Payload: out}, nil
}

// batchError turns one statement's failure into its answer.
func batchError(id string, err error) SQLBatchItem {
	item := SQLBatchItem{ID: id, Outcome: BatchError, ErrorClass: "store_unreachable"}
	var ue *UpstreamError
	if errors.As(err, &ue) {
		item.Status = ue.StatusCode
		switch {
		case ue.StoreType != "":
			item.ErrorClass = StripControls(ue.StoreType)
		case ue.StatusCode == http.StatusRequestEntityTooLarge:
			// Our own cap on the store's body, not the store's word.
			item.ErrorClass = "response_too_large"
		default:
			item.ErrorClass = "store_error"
		}
		msg := ue.StoreMessage
		if msg == "" {
			msg = ue.Message
		}
		item.Message = truncateRunes(StripControlsToSpace(msg), maxBatchErrorMessage)
	}
	if len(item.ErrorClass) > 64 {
		item.ErrorClass = item.ErrorClass[:64]
	}
	return item
}

// buildSQLResultWithin is buildSQLResult with a smaller budget. fits reports
// whether every row the store sent made it in.
func buildSQLResultWithin(res *sqlResponse, budget int) (SQLResult, bool) {
	if budget < 0 {
		budget = 0
	}
	r := buildSQLResultCapped(res, budget)
	return r, len(r.Rows) == len(res.Rows)
}

// batchItemOverhead bounds what an ok entry adds around its columns/types/rows.
func batchItemOverhead(id string) int {
	b, _ := json.Marshal(SQLBatchItem{ID: id, Outcome: BatchOK, Truncated: true})
	return jsonbTextBound(b) + len(`, "columns": [], "types": [], "rows": []`) + 2
}

// batchItemBound bounds one entry's JSONB text, plus the ", " that joins it.
func batchItemBound(item SQLBatchItem) int {
	b, err := json.Marshal(item)
	if err != nil {
		return maxSQLResultBytes
	}
	return jsonbTextBound(b) + 2
}

func truncateRunes(s string, n int) string {
	if utf8.RuneCountInString(s) <= n {
		return s
	}
	r := []rune(s)
	return string(r[:n])
}
