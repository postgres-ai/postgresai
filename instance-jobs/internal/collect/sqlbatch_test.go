package collect

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// batchStore answers each statement by its text: answers[sql] = {status, body}.
// Unknown statements get one row. It records the statements in the order posted.
type batchStore struct {
	client  *Client
	posted  []string
	answers map[string][2]string
	onPost  func(sql string)
}

func newBatchStore(t *testing.T) *batchStore {
	t.Helper()
	s := &batchStore{answers: map[string][2]string{}}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		q := sqlText(r)
		s.posted = append(s.posted, q)
		if s.onPost != nil {
			s.onPost(q)
		}
		a, ok := s.answers[q]
		if !ok {
			a = [2]string{"200", rowsJSON([]string{"q"}, []any{q})}
		}
		w.Header().Set("Content-Type", "application/json")
		var code int
		fmt.Sscan(a[0], &code)
		w.WriteHeader(code)
		w.Write([]byte(a[1]))
	}))
	t.Cleanup(srv.Close)
	s.client = NewClient(srv.URL, "tok", 10*time.Second)
	return s
}

func runBatch(ctx context.Context, s *batchStore, args string) (SQLBatchResult, error) {
	o, err := Run(ctx, s.client, KindSQLBatch, []byte(args), time.Date(2026, 12, 2, 12, 0, 0, 0, time.UTC))
	if err != nil {
		return SQLBatchResult{}, err
	}
	r, ok := o.Payload.(SQLBatchResult)
	if !ok {
		return SQLBatchResult{}, fmt.Errorf("payload is %T", o.Payload)
	}
	return r, nil
}

func stmts(pairs ...string) string {
	type st struct {
		ID    string `json:"id"`
		Query string `json:"query"`
	}
	var list []st
	for i := 0; i+1 < len(pairs); i += 2 {
		list = append(list, st{pairs[i], pairs[i+1]})
	}
	b, _ := json.Marshal(map[string]any{"statements": list})
	return string(b)
}

// Each statement is posted on its own, in the order given, and answered under
// its own id.
func TestSQLBatchAnswersEachStatementInOrder(t *testing.T) {
	s := newBatchStore(t)
	r, err := runBatch(context.Background(), s, stmts("p1.A", "select 1", "p1.B", "select 2", "p7.A", "select 3"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(s.posted, "|") != "select 1|select 2|select 3" {
		t.Fatalf("posted %q", s.posted)
	}
	if len(r.Results) != 3 {
		t.Fatalf("results = %+v", r.Results)
	}
	for i, id := range []string{"p1.A", "p1.B", "p7.A"} {
		got := r.Results[i]
		if got.ID != id || got.Outcome != BatchOK || len(got.Rows) != 1 || got.Columns[0] != "q" {
			t.Fatalf("result %d = %+v", i, got)
		}
	}
}

// A statement the store refuses is that statement's answer, with the store's own
// error type; the others are still answered, and nothing is retried.
func TestSQLBatchOneFailureKeepsTheOthers(t *testing.T) {
	s := newBatchStore(t)
	s.answers["select oom"] = [2]string{"413", `{"error":{"type":"out_of_memory","message":"Out of Memory Error: failed to allocate"}}`}
	s.answers["select big"] = [2]string{"413", `{"error":{"type":"result_too_large","message":"result exceeds 5 MiB"}}`}
	s.answers["select slow"] = [2]string{"408", `{"error":{"type":"timeout","message":"query timed out"}}`}
	r, err := runBatch(context.Background(), s, stmts("a", "select oom", "b", "select 1", "c", "select big", "d", "select slow"))
	if err != nil {
		t.Fatal(err)
	}
	want := []struct {
		outcome, class string
		status         int
	}{{BatchError, "out_of_memory", 413}, {BatchOK, "", 0}, {BatchError, "result_too_large", 413}, {BatchError, "timeout", 408}}
	for i, w := range want {
		got := r.Results[i]
		if got.Outcome != w.outcome || got.ErrorClass != w.class || got.Status != w.status {
			t.Fatalf("result %d = %+v, want %+v", i, got, w)
		}
	}
	if !strings.Contains(r.Results[0].Message, "Out of Memory") {
		t.Fatalf("message = %q", r.Results[0].Message)
	}
	if len(s.posted) != 4 {
		t.Fatalf("posted %d statements, want 4 (no retries)", len(s.posted))
	}
}

// Without a store error type, a 413 from our own body cap and a bare 5xx still
// get a class, and an unreachable store says so.
func TestSQLBatchErrorClassesWithoutAStoreType(t *testing.T) {
	s := newBatchStore(t)
	s.answers["select 5xx"] = [2]string{"502", `bad gateway`}
	r, err := runBatch(context.Background(), s, stmts("a", "select 5xx"))
	if err != nil {
		t.Fatal(err)
	}
	if got := r.Results[0]; got.ErrorClass != "store_error" || got.Status != 502 {
		t.Fatalf("got %+v", got)
	}
	if got := batchError("x", &UpstreamError{StatusCode: 413, Message: "response exceeded the size limit"}); got.ErrorClass != "response_too_large" {
		t.Fatalf("got %+v", got)
	}
	if got := batchError("x", errors.New("dial tcp: connection refused")); got.ErrorClass != "store_unreachable" || got.Status != 0 {
		t.Fatalf("got %+v", got)
	}
}

// bigRows is an answer of about n bytes.
func bigRows(n int) string {
	pad := strings.Repeat("x", 1000)
	var rows [][]any
	for i := 0; i*1010 < n; i++ {
		rows = append(rows, []any{pad})
	}
	return rowsJSON([]string{"pad"}, rows...)
}

// The batch shares one result budget. A statement that no longer fits is
// deferred whole (asked again in the next job), never cut; only the first
// answer of a batch is cut, as a lone sql job would be.
func TestSQLBatchDefersWhatNoLongerFits(t *testing.T) {
	s := newBatchStore(t)
	s.answers["select a"] = [2]string{"200", bigRows(600000)}
	s.answers["select b"] = [2]string{"200", bigRows(600000)}
	s.answers["select c"] = [2]string{"200", rowsJSON([]string{"n"}, []any{1})}
	r, err := runBatch(context.Background(), s, stmts("a", "select a", "b", "select b", "c", "select c"))
	if err != nil {
		t.Fatal(err)
	}
	if r.Results[0].Outcome != BatchOK || r.Results[0].Truncated {
		t.Fatalf("a = %s truncated=%v", r.Results[0].Outcome, r.Results[0].Truncated)
	}
	if r.Results[1].Outcome != BatchDeferred || r.Results[1].Rows != nil {
		t.Fatalf("b = %+v", r.Results[1].Outcome)
	}
	if r.Results[2].Outcome != BatchOK {
		t.Fatalf("c = %s; a small answer after a deferred one still fits", r.Results[2].Outcome)
	}
	assertWithinBudget(t, r)

	s2 := newBatchStore(t)
	s2.answers["select huge"] = [2]string{"200", bigRows(1500000)}
	r2, err := runBatch(context.Background(), s2, stmts("h", "select huge", "c", "select c"))
	if err != nil {
		t.Fatal(err)
	}
	if r2.Results[0].Outcome != BatchOK || !r2.Results[0].Truncated {
		t.Fatalf("first answer too big for any batch must be cut and marked, got %s truncated=%v", r2.Results[0].Outcome, r2.Results[0].Truncated)
	}
	assertWithinBudget(t, r2)
}

func assertWithinBudget(t *testing.T, r SQLBatchResult) {
	t.Helper()
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	if n := jsonbTextBound(b); n > maxSQLResultBytes {
		t.Fatalf("result is %d bytes of JSONB text, over %d", n, maxSQLResultBytes)
	}
}

// Once the job's time is up, the statements not yet run are deferred, and the
// one cut off mid-flight is deferred too rather than blamed.
func TestSQLBatchDefersWhenTheJobRunsOutOfTime(t *testing.T) {
	s := newBatchStore(t)
	ctx, cancel := context.WithCancel(context.Background())
	s.onPost = func(q string) {
		if q == "select 2" {
			cancel()
		}
	}
	r, err := runBatch(ctx, s, stmts("a", "select 1", "b", "select 2", "c", "select 3"))
	if err != nil {
		t.Fatal(err)
	}
	if r.Results[0].Outcome != BatchOK || r.Results[2].Outcome != BatchDeferred {
		t.Fatalf("results = %+v", r.Results)
	}
	if r.Results[1].Outcome == BatchError {
		t.Fatalf("a statement cut off by the job's deadline must not be reported as its own error: %+v", r.Results[1])
	}
	if len(s.posted) != 2 {
		t.Fatalf("posted %d, want 2", len(s.posted))
	}
}

// Malformed args fail the whole job as invalid_args, before anything is posted.
func TestSQLBatchRefusesMalformedArgs(t *testing.T) {
	var many []string
	for i := 0; i <= maxBatchStatements; i++ {
		many = append(many, fmt.Sprintf("s%d", i), "select 1")
	}
	cases := map[string]string{
		"not json":       `{"statements":`,
		"empty":          `{"statements":[]}`,
		"missing":        `{}`,
		"too many":       stmts(many...),
		"duplicate id":   stmts("a", "select 1", "a", "select 2"),
		"bad id":         stmts("a b", "select 1"),
		"empty id":       stmts("", "select 1"),
		"long id":        stmts(strings.Repeat("a", 65), "select 1"),
		"empty query":    stmts("a", "  "),
		"query too long": stmts("a", "select '"+strings.Repeat("x", maxSQLQueryBytes)+"'"),
	}
	for name, args := range cases {
		s := newBatchStore(t)
		if _, err := runBatch(context.Background(), s, args); !errors.Is(err, ErrInvalidArgs) {
			t.Errorf("%s: err = %v, want ErrInvalidArgs", name, err)
		}
		if len(s.posted) != 0 {
			t.Errorf("%s: posted %d statements", name, len(s.posted))
		}
	}
}
