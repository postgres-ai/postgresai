package supabase

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"gitlab.com/postgres-ai/postgresai/instance-jobs/internal/config"
)

// platform-all#1455: the bearer path, with the read-only Database Token Access token.

const fakeToken = "synthetic-oauth-token-do-not-use"
const fakeToken2 = "synthetic-oauth-token-2-do-not-use"

type fakeTokens struct {
	token, ref, status string
	calls, rereads     int
	rejectedSHA        []string
}

func (f *fakeTokens) Token(context.Context) (string, string, string) {
	f.calls++
	if f.token == "" {
		return "", "", f.status
	}
	return f.token, f.ref, "ok"
}

func (f *fakeTokens) Reread() { f.rereads++ }

func (f *fakeTokens) Rejected(ctx context.Context, sha string) (string, string, string) {
	f.rejectedSHA = append(f.rejectedSHA, sha)
	return f.Token(ctx)
}

type bearerRig struct {
	relay          *Relay
	handler        http.Handler
	logs           bytes.Buffer
	now            time.Time
	tokens         *fakeTokens
	credStatus     string            // what v1.supabase_host_metrics_credential answers
	credBody       map[string]string // a full answer instead (a working secret key)
	credCalls      int
	upstreamCalls  int
	answer         func(w http.ResponseWriter, r *http.Request) // the Management API
	reports        []string
	fixture        []byte
	seenAuth, path string
	mu             sync.Mutex // upstream handlers may outlive a client that gave up
}

func setupBearer(t *testing.T) *bearerRig {
	t.Helper()
	x := &bearerRig{now: time.Unix(1800000000, 0), credStatus: "consent_needed",
		tokens: &fakeTokens{token: fakeToken, ref: projectRef, status: "ok"}}
	var err error
	x.fixture, err = os.ReadFile("testdata/supabase_mgmt_metrics.prom")
	if err != nil {
		t.Fatal(err)
	}
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		w.Write(x.fixture)
	}
	upstream := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		x.mu.Lock()
		x.upstreamCalls++
		x.seenAuth, x.path = r.Header.Get("Authorization"), r.URL.Path
		x.mu.Unlock()
		if strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") && r.Host != "api.supabase.com" {
			t.Errorf("bearer path called host %q", r.Host)
		}
		x.answer(w, r)
	}))
	t.Cleanup(upstream.Close)
	rpc := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/rpc/supabase_host_metrics_credential" {
			t.Errorf("unexpected rpc %s", r.URL.Path)
		}
		x.credCalls++
		if x.credBody != nil {
			json.NewEncoder(w).Encode(x.credBody)
			return
		}
		json.NewEncoder(w).Encode(map[string]string{"status": x.credStatus})
	}))
	t.Cleanup(rpc.Close)
	cfg := config.Config{APIToken: "test-org-token", InstanceID: "test-instance", InstanceSecret: instanceSecret, APIBaseURL: rpc.URL, SupabaseHostMetrics: true}
	x.relay = New(func() (config.Config, error) { return cfg, nil }, slog.New(slog.NewTextHandler(&x.logs, &slog.HandlerOptions{Level: slog.LevelDebug}))).WithTokens(x.tokens)
	transport := upstream.Client().Transport.(*http.Transport).Clone()
	transport.TLSClientConfig = transport.TLSClientConfig.Clone()
	transport.TLSClientConfig.ServerName = "example.com"
	transport.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		return (&net.Dialer{}).DialContext(ctx, network, upstream.Listener.Addr().String())
	}
	x.relay.bearerClient.Transport = transport
	x.relay.client.Transport = transport
	x.relay.now = func() time.Time { return x.now }
	x.relay.report = func(status, sha string) { x.reports = append(x.reports, status+"/"+sha) }
	x.handler = x.relay.Handler()
	t.Cleanup(func() {
		for _, secret := range []string{fakeToken, fakeToken2, instanceSecret} {
			if strings.Contains(x.logs.String(), secret) {
				t.Error("a secret leaked into logs")
			}
		}
	})
	return x
}

func (x *bearerRig) get() *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	x.handler.ServeHTTP(w, httptest.NewRequest("GET", "/supabase/metrics", nil))
	return w
}

func (x *bearerRig) later(d time.Duration) { x.now = x.now.Add(d) }

// calls is the number of upstream requests so far (read under the handlers' lock).
func (x *bearerRig) calls() int {
	x.mu.Lock()
	defer x.mu.Unlock()
	return x.upstreamCalls
}

func TestBearerServesHostFamiliesOnly(t *testing.T) {
	x := setupBearer(t)
	w := x.get()
	if w.Code != 200 || x.calls() != 1 {
		t.Fatalf("code %d, upstream calls %d", w.Code, x.calls())
	}
	x.mu.Lock()
	auth, path := x.seenAuth, x.path
	x.mu.Unlock()
	if auth != "Bearer "+fakeToken || path != "/v1/projects/"+projectRef+"/analytics/endpoints/metrics" {
		t.Fatalf("auth %q path %q", auth, path)
	}
	body := w.Body.String()
	for _, want := range []string{"node_cpu_seconds_total{", "node_memory_MemAvailable_bytes{", `mountpoint="/data"`, `supabase_project_ref="` + projectRef + `"`} {
		if !strings.Contains(body, want) {
			t.Errorf("missing %s", want)
		}
	}
	for _, line := range strings.Split(strings.TrimSpace(body), "\n") {
		if !strings.HasPrefix(line, "node_") && !strings.HasPrefix(line, "# HELP node_") && !strings.HasPrefix(line, "# TYPE node_") {
			t.Fatalf("non-host line relayed: %s", line)
		}
	}
	if len(x.reports) != 1 || x.reports[0] != "ok/"+sha256Hex(fakeToken) {
		t.Fatalf("reports %v", x.reports)
	}
	// cached for expositionTTL, and an unchanged ok is not re-reported
	x.get()
	x.later(expositionTTL)
	x.get()
	if x.calls() != 2 || len(x.reports) != 1 {
		t.Fatalf("upstream calls %d, reports %v", x.calls(), x.reports)
	}
}

// Analytics first (platform-all#1455): a box that holds the read-only token never asks the
// platform for the project's secret key while the token path has data.
func TestReadOnlyTokenFirst(t *testing.T) {
	x := setupBearer(t)
	x.credStatus = "ok"
	w := x.get()
	if w.Code != 200 || w.Body.Len() == 0 || x.credCalls != 0 {
		t.Fatalf("code %d body %d secret-key fetches %d", w.Code, w.Body.Len(), x.credCalls)
	}
}

// The secret key is the fallback: no read-only grant, or a grant without Analytics. When the
// secret path has nothing either, the token path's answer stands (an empty 200, not an error).
func TestSecretKeyOnlyAsFallback(t *testing.T) {
	x := setupBearer(t)
	x.tokens.token, x.tokens.status = "", "consent_needed"
	if w := x.get(); w.Code != 200 || w.Body.Len() != 0 || x.credCalls != 1 {
		t.Fatalf("no grant: code %d body %q secret-key fetches %d", w.Code, w.Body.String(), x.credCalls)
	}
	y := setupBearer(t)
	y.answer = func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(403)
		io.WriteString(w, `{"message":"OAuth token missing required scopes (analytics_logs_read)"}`)
	}
	if w := y.get(); w.Code != 200 || w.Body.Len() != 0 || y.credCalls != 1 || len(y.reports) != 1 {
		t.Fatalf("scope missing: code %d secret-key fetches %d reports %v", w.Code, y.credCalls, y.reports)
	}
}

func TestNoTokensKeepsOldBehaviour(t *testing.T) {
	x := setupBearer(t)
	x.relay.tokens = nil
	w := x.get()
	if w.Code != 200 || w.Body.Len() != 0 || x.calls() != 0 {
		t.Fatalf("code %d body %q upstream %d", w.Code, w.Body.String(), x.calls())
	}
}

func TestScopeMissingBacksOffReportsAndRereads(t *testing.T) {
	x := setupBearer(t)
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(403)
		io.WriteString(w, `{"message":"OAuth token missing required scopes (analytics_logs_read) for GET /v1/projects/x/analytics/endpoints/metrics"}`)
	}
	w := x.get()
	if w.Code != 200 || w.Body.Len() != 0 {
		t.Fatalf("scope_missing must be an empty 200, got %d %q", w.Code, w.Body.String())
	}
	if len(x.reports) != 1 || x.reports[0] != "scope_missing/"+sha256Hex(fakeToken) {
		t.Fatalf("reports %v", x.reports)
	}
	if !strings.Contains(x.logs.String(), "Re-authorize Database Token Access") {
		t.Fatal("no actionable log line")
	}
	// inside the back-off: no upstream call
	x.later(time.Minute)
	x.get()
	x.later(scopeBackoff - 2*time.Minute)
	x.get()
	if x.calls() != 1 {
		t.Fatalf("upstream called during the back-off: %d", x.calls())
	}
	// after it: one re-read, then a new try; the customer re-authorized meanwhile
	x.later(2 * time.Minute)
	x.answer = func(w http.ResponseWriter, r *http.Request) { w.Write(x.fixture) }
	x.tokens.token = fakeToken2
	w = x.get()
	if w.Code != 200 || w.Body.Len() == 0 || x.tokens.rereads != 1 || x.calls() != 2 {
		t.Fatalf("code %d body %d rereads %d upstream %d", w.Code, w.Body.Len(), x.tokens.rereads, x.calls())
	}
	if x.reports[len(x.reports)-1] != "ok/"+sha256Hex(fakeToken2) {
		t.Fatalf("reports %v", x.reports)
	}
}

func TestScopeBackoffEndsWhenTokenChanges(t *testing.T) {
	x := setupBearer(t)
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(403)
		io.WriteString(w, `{"message":"OAuth token missing required scopes (analytics_logs_read)"}`)
	}
	x.get()
	x.tokens.token = fakeToken2 // a re-consent rotated the token
	x.answer = func(w http.ResponseWriter, r *http.Request) { w.Write(x.fixture) }
	x.later(time.Minute)
	w := x.get()
	if w.Code != 200 || w.Body.Len() == 0 || x.calls() != 2 {
		t.Fatalf("a new token must end the back-off: code %d upstream %d", w.Code, x.calls())
	}
}

func TestOtherForbiddenIsNotScopeMissing(t *testing.T) {
	x := setupBearer(t)
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(403)
		io.WriteString(w, `{"message":"project paused"}`)
	}
	w := x.get()
	if w.Code != 200 || w.Body.Len() != 0 || len(x.reports) != 0 {
		t.Fatalf("code %d reports %v", w.Code, x.reports)
	}
	x.later(time.Minute)
	x.get()
	if x.calls() != 1 {
		t.Fatalf("retried inside the 403 back-off: upstream %d", x.calls())
	}
	x.later(scopeBackoff)
	x.get()
	if x.calls() != 2 {
		t.Fatalf("not retried after the 403 back-off: upstream %d", x.calls())
	}
	if x.tokens.rereads != 0 { // a re-read happens on the first scrape after a scope back-off
		t.Fatalf("another 403 scheduled a token re-read: %d", x.tokens.rereads)
	}
}

func TestRejectedRetriesOnceWithNewerToken(t *testing.T) {
	x := setupBearer(t)
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") == "Bearer "+fakeToken {
			x.tokens.token = fakeToken2 // another box rotated the shared grant meanwhile
			w.WriteHeader(401)
			return
		}
		w.Write(x.fixture)
	}
	w := x.get()
	if w.Code != 200 || w.Body.Len() == 0 || x.calls() != 2 {
		t.Fatalf("code %d upstream %d", w.Code, x.calls())
	}
}

func TestRejectedWithoutNewerTokenBacksOffBriefly(t *testing.T) {
	x := setupBearer(t)
	x.answer = func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(401) }
	w := x.get()
	if w.Code != 503 || x.calls() != 1 || len(x.reports) != 0 {
		t.Fatalf("code %d upstream %d reports %v", w.Code, x.calls(), x.reports)
	}
	x.later(30 * time.Second)
	x.get()
	if x.calls() != 1 {
		t.Fatal("retried inside the 401 back-off")
	}
	x.later(rejectedBackoff)
	x.get()
	if x.calls() != 2 {
		t.Fatal("no retry after the 401 back-off")
	}
}

func TestRateLimitHonoursRetryAfter(t *testing.T) {
	x := setupBearer(t)
	x.answer = func(w http.ResponseWriter, r *http.Request) { w.Header().Set("Retry-After", "120"); w.WriteHeader(429) }
	w := x.get()
	if w.Code != 503 || len(x.reports) != 0 {
		t.Fatalf("code %d reports %v", w.Code, x.reports)
	}
	x.later(90 * time.Second)
	x.get()
	if x.calls() != 1 {
		t.Fatal("called inside Retry-After")
	}
	x.later(31 * time.Second)
	x.get()
	if x.calls() != 2 {
		t.Fatal("no call after Retry-After")
	}
}

func TestUpstreamOutageIsBadGatewayNoReport(t *testing.T) {
	x := setupBearer(t)
	x.answer = func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(503) }
	w := x.get()
	if w.Code != 502 || len(x.reports) != 0 {
		t.Fatalf("code %d reports %v", w.Code, x.reports)
	}
}

func TestTokenPendingAndConsent(t *testing.T) {
	x := setupBearer(t)
	x.tokens.token, x.tokens.status = "", "upstream_error"
	if w := x.get(); w.Code != 503 || x.calls() != 0 {
		t.Fatalf("no token yet must be 503 without an upstream call, got %d", w.Code)
	}
	x.tokens.status = "consent_needed"
	x.later(expositionTTL)
	if w := x.get(); w.Code != 200 || w.Body.Len() != 0 {
		t.Fatalf("revoked grant must be an empty 200, got %d", w.Code)
	}
	if len(x.reports) != 0 {
		t.Fatalf("reported %v", x.reports)
	}
}

func TestBadProjectRefNeverCalled(t *testing.T) {
	x := setupBearer(t)
	x.tokens.ref = "../../v1/organizations"
	if w := x.get(); w.Code != 503 || x.calls() != 0 {
		t.Fatalf("code %d upstream %d", w.Code, x.calls())
	}
}

func TestReportResentAfterInterval(t *testing.T) {
	x := setupBearer(t)
	x.get()
	x.later(reportEvery)
	x.get()
	if len(x.reports) != 2 {
		t.Fatalf("reports %v", x.reports)
	}
}

func TestScopeBackoffOverride(t *testing.T) {
	r := New(nil, nil)
	if r.WithScopeBackoff(30*time.Second).scopeWait != scopeBackoff {
		t.Fatal("a wait under 1 minute must be ignored")
	}
	if r.WithScopeBackoff(time.Minute).scopeWait != time.Minute {
		t.Fatal("a 1 minute wait must be taken")
	}
}

// S12 (found on the rig 2026-12-15): another box on the same grant rotates the token and Supabase
// revokes the old one. With the real DBTokenRelay (which caches its token), the relay must get the
// grant's newer token from the platform on the 401, not keep the revoked one until its cache ends.
func TestRotatedByAnotherBoxRecoversWithRealTokenRelay(t *testing.T) {
	x := setupBearer(t)
	kept, valid := fakeToken, fakeToken // the platform's kept token; the one Supabase accepts
	platform := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/rpc/supabase_db_token_credential" {
			t.Errorf("unexpected rpc %s", r.URL.Path)
		}
		var body map[string]any
		json.NewDecoder(r.Body).Decode(&body)
		if s, _ := body["rejected_token_sha256"].(string); s != "" && s == sha256Hex(kept) {
			kept = fakeToken2 + "-rotated-here" // the rejected token is still the kept one: rotate it
		}
		json.NewEncoder(w).Encode(map[string]any{"status": "ok", "project_ref": "abcdefghijklmnopqrst",
			"role": "postgres_ai_user_ro", "access_token": kept, "expires_at": x.now.Add(24 * time.Hour).Format(time.RFC3339)})
	}))
	t.Cleanup(platform.Close)
	cfg := config.Config{SupabaseDBToken: true, SupabaseDBTokenSecret: "relay-secret-32bytes", APIBaseURL: platform.URL,
		APIToken: "test-org-token", InstanceID: "test-instance", InstanceSecret: instanceSecret}
	tokens := NewDBTokenRelay(func() (config.Config, error) { return cfg, nil }, slog.New(slog.NewTextHandler(io.Discard, nil)))
	tokens.now = func() time.Time { return x.now }
	x.relay.WithTokens(tokens)
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+valid {
			w.WriteHeader(401)
			return
		}
		w.Write(x.fixture)
	}
	if w := x.get(); w.Code != 200 {
		t.Fatalf("first scrape: %d", w.Code)
	}
	// Another box rotates the grant's token; Supabase revokes the old one.
	kept, valid = fakeToken2, fakeToken2
	x.later(time.Minute)
	if w := x.get(); w.Code != 200 || w.Body.Len() == 0 {
		t.Fatalf("scrape after another box rotated: %d (the relay kept the revoked token)", w.Code)
	}
	if kept != fakeToken2 {
		t.Fatal("the relay rotated the grant's token again instead of taking the platform's newer one")
	}
}

// A grant without Analytics while the secret key still serves host metrics: no "scope missing"
// report (the Console would ask for a permission the customer does not need now).
func TestScopeMissingNotReportedWhenSecretKeyServes(t *testing.T) {
	x := setupBearer(t)
	x.credBody = map[string]string{"status": "ok", "project_ref": "abcdefghijklmnopqrst",
		"metrics_url": "https://abcdefghijklmnopqrst.supabase.co/customer/v1/privileged/metrics",
		"username":    "service_role", "password": "synthetic-secret-key"}
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
			w.WriteHeader(403)
			io.WriteString(w, `{"message":"OAuth token missing required scopes (analytics_logs_read)"}`)
			return
		}
		w.Write(x.fixture) // the secret-key path
	}
	if w := x.get(); w.Code != 200 || w.Body.Len() == 0 {
		t.Fatalf("the secret key must serve: %d", w.Code)
	}
	if len(x.reports) != 0 {
		t.Fatalf("reported %v while the secret key serves host metrics", x.reports)
	}
}

// A 200 without node_* series is no data: not reported as "ok".
func TestOKOnlyWithHostSeries(t *testing.T) {
	x := setupBearer(t)
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "pgbouncer_up{supabase_project_ref=\"abcdefghijklmnopqrst\"} 1\n")
	}
	if w := x.get(); w.Code != 200 || w.Body.Len() != 0 {
		t.Fatalf("code %d body %q", w.Code, w.Body.String())
	}
	if len(x.reports) != 0 {
		t.Fatalf("reported %v for an answer without host series", x.reports)
	}
}

// The newer token refused too: the long wait, so the relay does not rotate the grant every minute.
func TestFreshTokenRefusedWaitsLong(t *testing.T) {
	x := setupBearer(t)
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") == "Bearer "+fakeToken {
			x.tokens.token = fakeToken2 // a newer token appears...
		}
		w.WriteHeader(401) // ...and is refused as well
	}
	x.get()
	if x.calls() != 2 {
		t.Fatalf("upstream %d", x.calls())
	}
	x.later(rejectedBackoff + time.Second)
	x.get()
	if x.calls() != 2 {
		t.Fatal("retried a refused fresh token after the short wait")
	}
	x.later(scopeBackoff)
	x.get()
	if x.calls() != 3 {
		t.Fatalf("not retried after the long wait: upstream %d", x.calls())
	}
}

// A Management API that does not answer: the scrape ends within its budget and the next scrapes
// skip the token path for a while, so the secret-key fallback gets the time.
func TestUnreachableManagementAPIStaysInBudget(t *testing.T) {
	x := setupBearer(t)
	x.relay.budget = 300 * time.Millisecond
	x.relay.bearerClient.Timeout = 100 * time.Millisecond // the client gives up before the scrape's deadline
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-release:
		case <-r.Context().Done():
			panic(http.ErrAbortHandler) // not an empty 200, which can win the race with the timeout
		}
	}
	start := time.Now()
	x.get()
	if d := time.Since(start); d > 2*time.Second {
		t.Fatalf("scrape took %s, budget 300ms", d)
	}
	calls := x.calls()
	x.later(30 * time.Second)
	x.get()
	if x.calls() != calls {
		t.Fatal("the token path was retried inside the unreachable back-off")
	}
	x.later(transportBackoff + expositionTTL) // past a fast failure's wait, not a timeout's
	x.get()
	if x.calls() != calls {
		t.Fatal("a timeout's wait ended after a fast failure's one minute")
	}
	x.later(unreachableBackoff)
	x.get()
	if x.calls() != calls+1 {
		t.Fatalf("not retried after the back-off: upstream %d", x.calls())
	}
}

// The wait after a refused rotation is fixed: the rig setting does not change the rotation rate.
func TestRotatedRejectedWaitIgnoresScopeSetting(t *testing.T) {
	x := setupBearer(t)
	x.relay.WithScopeBackoff(time.Minute)
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") == "Bearer "+fakeToken {
			x.tokens.token = fakeToken2
		}
		w.WriteHeader(401)
	}
	x.get()
	if len(x.tokens.rejectedSHA) != 1 || x.tokens.rejectedSHA[0] != sha256Hex(fakeToken) {
		t.Fatalf("Rejected got %v, want the refused token's SHA-256", x.tokens.rejectedSHA)
	}
	x.later(2 * time.Minute)
	x.get()
	if x.calls() != 2 {
		t.Fatalf("retried a refused rotation after the rig's 1m scope wait: upstream %d", x.calls())
	}
}

// A box that has host metrics through the secret key keeps them whatever the token path answers,
// and reports nothing.
func TestSecretKeyServesWhenTokenPathHasNoData(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status string // the token source's status when no token
		code   int    // the Management API's answer otherwise
	}{
		{"token pending", "pending", 0},
		{"no read-only grant", "consent_needed", 0},
		{"401", "", 401},
		{"429", "", 429},
		{"500", "", 500},
		{"200 without node_*", "", 200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			x := setupBearer(t)
			if tc.status != "" {
				x.tokens.token, x.tokens.status = "", tc.status
			}
			x.credBody = map[string]string{"status": "ok", "project_ref": "abcdefghijklmnopqrst",
				"metrics_url": "https://abcdefghijklmnopqrst.supabase.co/customer/v1/privileged/metrics",
				"username":    "service_role", "password": "synthetic-secret-key"}
			x.answer = func(w http.ResponseWriter, r *http.Request) {
				if strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
					if tc.code == 200 {
						io.WriteString(w, "pg_up 1\n")
						return
					}
					w.WriteHeader(tc.code)
					return
				}
				w.Write(x.fixture)
			}
			if w := x.get(); w.Code != 200 || w.Body.Len() == 0 {
				t.Fatalf("the secret key must serve: code %d body %d bytes", w.Code, w.Body.Len())
			}
			if len(x.reports) != 0 {
				t.Fatalf("reported %v while the secret key serves", x.reports)
			}
		})
	}
}

// The budget gate skips only platform calls: a cached secret key still serves when the token path
// used most of the scrape's time, and with no cached key no platform call starts late.
func TestSpentBudgetSkipsOnlyPlatformCalls(t *testing.T) {
	x := setupBearer(t)
	x.credBody = map[string]string{"status": "ok", "project_ref": "abcdefghijklmnopqrst",
		"metrics_url": "https://abcdefghijklmnopqrst.supabase.co/customer/v1/privileged/metrics",
		"username":    "service_role", "password": "synthetic-secret-key"}
	tokenCode := 500
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
			w.WriteHeader(tokenCode)
			return
		}
		w.Write(x.fixture)
	}
	// No cached key and no time left: neither the secret-key fetch nor a rotation starts.
	x.relay.budget = 2 * time.Second // room for the API call, not for a 10 s platform call
	x.get()
	tokenCode = 401
	x.later(time.Hour)
	x.get()
	if x.credCalls != 0 || len(x.tokens.rejectedSHA) != 0 {
		t.Fatalf("platform called with the budget spent: credential fetches %d, rotations %v", x.credCalls, x.tokens.rejectedSHA)
	}
	// With time: the key is fetched and cached.
	x.relay.budget = scrapeBudget
	tokenCode = 500
	x.later(time.Hour)
	if w := x.get(); w.Code != 200 || w.Body.Len() == 0 || x.credCalls != 1 {
		t.Fatalf("fallback with time: code %d, credential fetches %d", w.Code, x.credCalls)
	}
	// The cached key serves even when the token path left no time.
	x.relay.budget = 2 * time.Second // room for the API call, not for a 10 s platform call
	x.later(time.Minute)
	if w := x.get(); w.Code != 200 || w.Body.Len() == 0 {
		t.Fatalf("a cached secret key must serve with the budget spent: code %d", w.Code)
	}
}

// A scrape that runs out of its own time is not the Management API's fault: no unreachable wait.
func TestOwnDeadlineIsNotUnreachable(t *testing.T) {
	x := setupBearer(t)
	x.relay.budget = 100 * time.Millisecond
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-release:
		case <-r.Context().Done():
			panic(http.ErrAbortHandler) // not an empty 200, which can win the race with the timeout
		}
	}
	x.get()
	x.later(expositionTTL)
	x.get()
	if x.calls() != 2 {
		t.Fatalf("own deadline started the unreachable wait: upstream %d", x.calls())
	}
}

// When the token lacks Analytics: Read and the secret-key path fails too, that scrape reports the
// missing scope; with the budget spent, a refused secret key is not re-fetched from the platform.
func TestScopeReportedWhenFallbackFails(t *testing.T) {
	x := setupBearer(t)
	x.credBody = map[string]string{"status": "ok", "project_ref": "abcdefghijklmnopqrst",
		"metrics_url": "https://abcdefghijklmnopqrst.supabase.co/customer/v1/privileged/metrics",
		"username":    "service_role", "password": "synthetic-secret-key"}
	tokenCode, keyCode := 500, 200
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
			w.WriteHeader(tokenCode)
			if tokenCode == 403 {
				io.WriteString(w, `{"message":"OAuth token missing required scopes (analytics_logs_read)"}`)
			}
			return
		}
		if keyCode != 200 {
			w.WriteHeader(keyCode)
			return
		}
		w.Write(x.fixture)
	}
	if w := x.get(); w.Code != 200 || x.credCalls != 1 { // the key is fetched and cached
		t.Fatalf("priming: code %d, credential fetches %d", w.Code, x.credCalls)
	}
	x.later(fetchCooldown + time.Minute) // past the cooldown, the key still cached
	x.relay.budget = 2 * time.Second     // room for the upstream calls, not for a platform call
	tokenCode, keyCode = 403, 401
	x.get()
	if x.credCalls != 1 {
		t.Fatalf("a refused key was re-fetched with the budget spent: %d fetches", x.credCalls)
	}
	if len(x.reports) != 1 || !strings.HasPrefix(x.reports[0], "scope_missing") {
		t.Fatalf("reports %v, want scope_missing from this scrape", x.reports)
	}
}

// With no cached key and no time for its fetch, the token path's missing scope is still reported.
func TestScopeReportedWhenBudgetSkipsFetch(t *testing.T) {
	x := setupBearer(t)
	x.relay.budget = 2 * time.Second
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(403)
		io.WriteString(w, `{"message":"OAuth token missing required scopes (analytics_logs_read)"}`)
	}
	x.get()
	if x.credCalls != 0 || len(x.reports) != 1 {
		t.Fatalf("credential fetches %d, reports %v", x.credCalls, x.reports)
	}
}

// A fast transport failure (connection refused) waits one minute, not the timeout's five.
func TestFastTransportFailureWaitsOneMinute(t *testing.T) {
	x := setupBearer(t)
	x.relay.bearerClient.Transport = &http.Transport{DialContext: func(context.Context, string, string) (net.Conn, error) {
		return nil, &net.OpError{Op: "dial", Net: "tcp", Err: errors.New("connection refused")}
	}}
	x.get()
	x.later(expositionTTL)
	before := x.tokens.calls
	x.get() // inside the wait: the token path is not tried
	if x.tokens.calls != before {
		t.Fatal("the token path was retried inside the wait")
	}
	x.later(transportBackoff)
	x.get()
	if x.tokens.calls == before {
		t.Fatal("the token path was not retried after the one-minute wait")
	}
}

// Both paths failing on every scrape log once per status per hour, not on every scrape: a scope
// refusal, a Management API 5xx, and a Management API that times out (whose back-off scrapes must
// keep the same status as the scrape that timed out).
func TestFailingPathsDoNotFloodTheLog(t *testing.T) {
	for _, tc := range []struct {
		name  string
		token func(w http.ResponseWriter, r *http.Request)
		hang  bool
	}{
		{"scope missing", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(403)
			io.WriteString(w, `{"message":"OAuth token missing required scopes (analytics_logs_read)"}`)
		}, false},
		{"5xx", func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(502) }, false},
		{"timeout", func(w http.ResponseWriter, r *http.Request) {
			<-r.Context().Done()
			panic(http.ErrAbortHandler) // returning would send an empty 200, which can win the race with the timeout
		}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			x := setupBearer(t)
			x.credBody = map[string]string{"status": "ok", "project_ref": "abcdefghijklmnopqrst",
				"metrics_url": "https://abcdefghijklmnopqrst.supabase.co/customer/v1/privileged/metrics",
				"username":    "service_role", "password": "synthetic-secret-key"}
			x.relay.WithScopeBackoff(time.Minute)
			if tc.hang {
				x.relay.bearerClient.Timeout = 50 * time.Millisecond
			}
			x.answer = func(w http.ResponseWriter, r *http.Request) {
				if strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
					tc.token(w, r)
					return
				}
				w.WriteHeader(500)
			}
			for i := 0; i < 60; i++ { // an hour of 60 s scrapes
				x.get()
				x.later(time.Minute - time.Second)
			}
			if n := strings.Count(x.logs.String(), "level=WARN"); n > 2 {
				t.Fatalf("%d WARN lines in an hour, want at most one per path:\n%s", n, x.logs.String())
			}
		})
	}
}

// A token-path failure is not logged when the secret key serves.
func TestTokenFailureSilentWhenSecretKeyServes(t *testing.T) {
	x := setupBearer(t)
	x.credBody = map[string]string{"status": "ok", "project_ref": "abcdefghijklmnopqrst",
		"metrics_url": "https://abcdefghijklmnopqrst.supabase.co/customer/v1/privileged/metrics",
		"username":    "service_role", "password": "synthetic-secret-key"}
	x.answer = func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.Header.Get("Authorization"), "Bearer ") {
			w.WriteHeader(502)
			return
		}
		w.Write(x.fixture)
	}
	if w := x.get(); w.Code != 200 {
		t.Fatalf("code %d", w.Code)
	}
	if strings.Contains(x.logs.String(), "level=WARN") {
		t.Fatalf("logged while the secret key serves:\n%s", x.logs.String())
	}
}
