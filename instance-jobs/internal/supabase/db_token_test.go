package supabase

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"gitlab.com/postgres-ai/postgresai/instance-jobs/internal/config"
)

func TestDBTokenRelayAuthAndCache(t *testing.T) {
	var calls atomic.Int32
	var lastRejected atomic.Value
	now := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/rpc/supabase_db_token_credential" {
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("instance-secret") != "inst-secret-hex" {
			w.WriteHeader(http.StatusForbidden)
			return
		}
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if v, ok := body["rejected_token_sha256"].(string); ok {
			lastRejected.Store(v)
		} else {
			lastRejected.Store("")
		}
		n := calls.Add(1)
		tok := "sbp_tok_1"
		if n > 1 {
			tok = "sbp_tok_2"
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status":       "ok",
			"project_ref":  "abcdefghijklmnopqrst",
			"role":         "postgresai_user_12345678",
			"access_token": tok,
			"expires_at":   now.Add(24 * time.Hour).Format(time.RFC3339),
		})
	}))
	defer srv.Close()

	secret := "relay-secret-32bytes"
	cfg := config.Config{
		SupabaseDBToken:       true,
		SupabaseDBTokenSecret: secret,
		APIBaseURL:            srv.URL,
		APIToken:              "org-api-token",
		InstanceID:            "11111111-1111-1111-1111-111111111111",
		InstanceSecret:        "inst-secret-hex",
	}

	relay := NewDBTokenRelay(func() (config.Config, error) { return cfg, nil }, slog.New(slog.NewTextHandler(io.Discard, nil)))
	relay.now = func() time.Time { return now }
	h := relay.Handler()

	// Missing Authorization -> 401
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/supabase/db-token", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without bearer, got %d", rec.Code)
	}

	// Wrong bearer -> 401
	req := httptest.NewRequest(http.MethodGet, "/supabase/db-token", nil)
	req.Header.Set("Authorization", "Bearer wrong")
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 on wrong bearer, got %d", rec.Code)
	}

	// Valid bearer -> 200 and caches
	req = httptest.NewRequest(http.MethodGet, "/supabase/db-token", nil)
	req.Header.Set("Authorization", "Bearer "+secret)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d (%s)", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("Cache-Control") != "no-store" {
		t.Fatalf("expected Cache-Control: no-store, got %q", rec.Header().Get("Cache-Control"))
	}
	var got struct {
		Token string `json:"token"`
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &got)
	if got.Token != "sbp_tok_1" {
		t.Fatalf("got token %q, want sbp_tok_1", got.Token)
	}

	// Second call within cache window hits memory (calls stays 1)
	req = httptest.NewRequest(http.MethodGet, "/supabase/db-token", nil)
	req.Header.Set("Authorization", "Bearer "+secret)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || calls.Load() != 1 {
		t.Fatalf("expected cache hit (code=%d calls=%d)", rec.Code, calls.Load())
	}

	// ?refresh=1 sends rejected_token_sha256 of sbp_tok_1 and rotates to sbp_tok_2
	req = httptest.NewRequest(http.MethodGet, "/supabase/db-token?refresh=1", nil)
	req.Header.Set("Authorization", "Bearer "+secret)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || calls.Load() != 2 {
		t.Fatalf("expected refresh call (code=%d calls=%d)", rec.Code, calls.Load())
	}
	sum := sha256.Sum256([]byte("sbp_tok_1"))
	wantSHA := hex.EncodeToString(sum[:])
	if lastRejected.Load() != wantSHA {
		t.Fatalf("rejected_token_sha256 = %v, want %s", lastRejected.Load(), wantSHA)
	}
	_ = json.Unmarshal(rec.Body.Bytes(), &got)
	if got.Token != "sbp_tok_2" {
		t.Fatalf("got token %q, want sbp_tok_2", got.Token)
	}

	// Immediate second ?refresh=1 within 30s debounce returns cached sbp_tok_2 without calling platform
	req = httptest.NewRequest(http.MethodGet, "/supabase/db-token?refresh=1", nil)
	req.Header.Set("Authorization", "Bearer "+secret)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || calls.Load() != 2 {
		t.Fatalf("expected debounced refresh (code=%d calls=%d)", rec.Code, calls.Load())
	}

	// After 1h max cache TTL, normal GET re-fetches
	now = now.Add(61 * time.Minute)
	req = httptest.NewRequest(http.MethodGet, "/supabase/db-token", nil)
	req.Header.Set("Authorization", "Bearer "+secret)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || calls.Load() != 3 {
		t.Fatalf("expected TTL re-fetch (code=%d calls=%d)", rec.Code, calls.Load())
	}
}

func TestDBTokenRelayFailClosedWhenSecretUnset(t *testing.T) {
	cfg := config.Config{SupabaseDBToken: true, SupabaseDBTokenSecret: ""}
	relay := NewDBTokenRelay(func() (config.Config, error) { return cfg, nil }, slog.New(slog.NewTextHandler(io.Discard, nil)))
	req := httptest.NewRequest(http.MethodGet, "/supabase/db-token", nil)
	req.Header.Set("Authorization", "Bearer ")
	rec := httptest.NewRecorder()
	relay.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 when secret unset, got %d", rec.Code)
	}
}

func TestDBTokenRelayBootRaceNoCooldownOnMissingInstanceSecret(t *testing.T) {
	now := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status":       "ok",
			"project_ref":  "abcdefghijklmnopqrst",
			"role":         "postgresai_user_12345678",
			"access_token": "sbp_boot_ok",
			"expires_at":   now.Add(24 * time.Hour).Format(time.RFC3339),
		})
	}))
	defer srv.Close()

	cfg := config.Config{
		SupabaseDBToken:       true,
		SupabaseDBTokenSecret: "sec",
		APIBaseURL:            srv.URL,
		APIToken:              "org-api-token",
		InstanceID:            "11111111-1111-1111-1111-111111111111",
		InstanceSecret:        "", // not written yet on initial boot
	}
	relay := NewDBTokenRelay(func() (config.Config, error) { return cfg, nil }, slog.New(slog.NewTextHandler(io.Discard, nil)))
	relay.now = func() time.Time { return now }
	h := relay.Handler()

	// First call: 503 instance_secret_missing
	req := httptest.NewRequest(http.MethodGet, "/supabase/db-token", nil)
	req.Header.Set("Authorization", "Bearer sec")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503, got %d", rec.Code)
	}

	// 2 seconds later, provisioning writes instance_secret -> must succeed immediately without 5m cooldown
	now = now.Add(2 * time.Second)
	cfg.InstanceSecret = "inst-secret-now-ready"
	req = httptest.NewRequest(http.MethodGet, "/supabase/db-token", nil)
	req.Header.Set("Authorization", "Bearer sec")
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected immediate 200 after instance_secret arrives, got %d (%s)", rec.Code, rec.Body.String())
	}
}

// While a new box is deployed, the platform answers not_supabase until it marks the box
// active, seconds to minutes after the relay's first fetch. Before the first token, for 15
// minutes after that fetch, not_supabase is retried after 20 s instead of the 5-minute
// fetch cooldown. consent_needed, and not_supabase after the first token or past the
// window, keep 5 minutes.
func TestDBTokenRelayBootRaceNotSupabaseShortCooldown(t *testing.T) {
	type step struct {
		at        time.Duration // since the first request
		query     string
		answer    string // the platform's status from now on ("" keeps the previous one)
		secret    bool   // instance_secret present from now on
		wantCode  int
		wantCalls int32
	}
	ok, unavailable := http.StatusOK, http.StatusServiceUnavailable
	for _, tc := range []struct {
		name  string
		steps []step
	}{
		{"activated after the first fetch", []step{
			{at: 0, answer: "not_supabase", secret: true, wantCode: unavailable, wantCalls: 1},
			{at: 20*time.Second - time.Millisecond, wantCode: unavailable, wantCalls: 1},
			{at: 20 * time.Second, answer: "ok", wantCode: ok, wantCalls: 2},
		}},
		{"never token-enabled: short retries end at 15 min", []step{
			{at: 0, answer: "not_supabase", secret: true, wantCode: unavailable, wantCalls: 1},
			{at: 14*time.Minute + 20*time.Second, wantCode: unavailable, wantCalls: 2},
			{at: 14*time.Minute + 40*time.Second, wantCode: unavailable, wantCalls: 3},
			{at: 15 * time.Minute, wantCode: unavailable, wantCalls: 3},
			{at: 19*time.Minute + 40*time.Second - time.Millisecond, wantCode: unavailable, wantCalls: 3},
			{at: 19*time.Minute + 40*time.Second, wantCode: unavailable, wantCalls: 4},
		}},
		{"consent_needed keeps 5 min", []step{
			{at: 0, answer: "consent_needed", secret: true, wantCode: unavailable, wantCalls: 1},
			{at: 20 * time.Second, answer: "ok", wantCode: unavailable, wantCalls: 1},
			{at: 5 * time.Minute, wantCode: ok, wantCalls: 2},
		}},
		{"refresh=1 waits for the short cooldown too", []step{
			{at: 0, answer: "not_supabase", secret: true, wantCode: unavailable, wantCalls: 1},
			{at: 20*time.Second - time.Millisecond, query: "?refresh=1", answer: "ok", wantCode: unavailable, wantCalls: 1},
			{at: 20 * time.Second, query: "?refresh=1", wantCode: ok, wantCalls: 2},
		}},
		{"window starts at the first fetch, not a request without the secret", []step{
			{at: 0, answer: "not_supabase", wantCode: unavailable, wantCalls: 0},
			{at: 16 * time.Minute, secret: true, wantCode: unavailable, wantCalls: 1},
			{at: 16*time.Minute + 20*time.Second, answer: "ok", wantCode: ok, wantCalls: 2},
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			var answer atomic.Value
			answer.Store("")
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if a := answer.Load().(string); a != "ok" {
					_ = json.NewEncoder(w).Encode(map[string]string{"status": a})
					return
				}
				_, _ = io.WriteString(w, `{"status":"ok","access_token":"sbp_after_activation"}`)
			}))
			defer srv.Close()
			cfg := config.Config{
				SupabaseDBToken: true, SupabaseDBTokenSecret: "sec", APIBaseURL: srv.URL,
				APIToken: "org-api-token", InstanceID: "11111111-1111-1111-1111-111111111111",
			}
			relay := NewDBTokenRelay(func() (config.Config, error) { return cfg, nil }, slog.New(slog.NewTextHandler(io.Discard, nil)))
			start := time.Date(2026, 12, 8, 16, 54, 0, 0, time.UTC)
			now := start
			relay.now = func() time.Time { return now }
			h := relay.Handler()
			for _, st := range tc.steps {
				now = start.Add(st.at)
				if st.answer != "" {
					answer.Store(st.answer)
				}
				if st.secret {
					cfg.InstanceSecret = "inst-secret"
				}
				req := httptest.NewRequest(http.MethodGet, "/supabase/db-token"+st.query, nil)
				req.Header.Set("Authorization", "Bearer sec")
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, req)
				if rec.Code != st.wantCode || calls.Load() != st.wantCalls {
					t.Fatalf("at %s%s: HTTP %d, calls %d; want %d, %d", st.at, st.query, rec.Code, calls.Load(), st.wantCode, st.wantCalls)
				}
			}
		})
	}
}

func TestDBTokenRelayFetchCooldown(t *testing.T) {
	for _, tc := range []struct {
		name  string
		delay time.Duration
	}{
		{"network", 20 * time.Second},
		{"5xx", 20 * time.Second},
		{"upstream_error", 20 * time.Second},
		{"invalid_credential", 20 * time.Second},
		{"consent_needed", 5 * time.Minute},
		{"not_supabase", 5 * time.Minute},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch calls.Add(1) {
				case 1:
					_, _ = io.WriteString(w, `{"status":"ok","access_token":"old"}`)
					return
				case 3:
					var body map[string]string
					if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
						t.Error(err)
					}
					if tc.delay == 20*time.Second && body["rejected_token_sha256"] != sha256Hex("old") {
						t.Error("retry lost the rejected token hash")
					}
					_, _ = io.WriteString(w, `{"status":"ok","access_token":"recovered"}`)
					return
				}
				switch tc.name {
				case "network":
					panic(http.ErrAbortHandler)
				case "5xx":
					w.WriteHeader(http.StatusBadGateway)
				case "invalid_credential":
					_, _ = io.WriteString(w, `{"status":"ok","access_token":""}`)
				default:
					_ = json.NewEncoder(w).Encode(map[string]string{"status": tc.name})
				}
			}))
			defer srv.Close()
			cfg := config.Config{
				SupabaseDBToken: true, SupabaseDBTokenSecret: "sec", APIBaseURL: srv.URL,
				APIToken: "org-api-token", InstanceID: "11111111-1111-1111-1111-111111111111", InstanceSecret: "inst-secret",
			}
			relay := NewDBTokenRelay(func() (config.Config, error) { return cfg, nil }, slog.New(slog.NewTextHandler(io.Discard, nil)))
			start := time.Now()
			now := start
			relay.now = func() time.Time { return now }
			h := relay.Handler()
			check := func(query string, wantStatus int, wantCalls int32) {
				t.Helper()
				req := httptest.NewRequest(http.MethodGet, "/supabase/db-token"+query, nil)
				req.Header.Set("Authorization", "Bearer sec")
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, req)
				if rec.Code != wantStatus || calls.Load() != wantCalls {
					t.Fatalf("at %s%s: HTTP %d, calls %d; want %d, %d", now.Sub(start), query, rec.Code, calls.Load(), wantStatus, wantCalls)
				}
			}
			check("", http.StatusOK, 1)
			check("?refresh=1", http.StatusServiceUnavailable, 2)
			now = start.Add(tc.delay - time.Millisecond)
			check("", http.StatusServiceUnavailable, 2)
			check("?refresh=1", http.StatusServiceUnavailable, 2)
			now = start.Add(tc.delay)
			check("", http.StatusOK, 3)
		})
	}
}

func TestDBTokenRelayHeldShortTTLServes200DuringCooldown(t *testing.T) {
	var calls atomic.Int32
	now := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)
	// Platform returns a held token with 20m left (< dbTokenRefreshMargin).
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status":       "ok",
			"role":         "postgresai_user_12345678",
			"access_token": "sbp_held_20m",
			"expires_at":   now.Add(20 * time.Minute).Format(time.RFC3339),
		})
	}))
	defer srv.Close()

	cfg := config.Config{
		SupabaseDBToken:       true,
		SupabaseDBTokenSecret: "sec",
		APIBaseURL:            srv.URL,
		APIToken:              "org-api-token",
		InstanceID:            "11111111-1111-1111-1111-111111111111",
		InstanceSecret:        "inst-secret",
	}
	relay := NewDBTokenRelay(func() (config.Config, error) { return cfg, nil }, slog.New(slog.NewTextHandler(io.Discard, nil)))
	relay.now = func() time.Time { return now }
	h := relay.Handler()

	// Request 1 fetches the held token (200).
	req := httptest.NewRequest(http.MethodGet, "/supabase/db-token", nil)
	req.Header.Set("Authorization", "Bearer sec")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("req1: expected 200, got %d (%s)", rec.Code, rec.Body.String())
	}

	// Request 2 arrives 2s later during fetchCooldown -> must still serve 200 (never 503 {"status":"ok"}).
	now = now.Add(2 * time.Second)
	req = httptest.NewRequest(http.MethodGet, "/supabase/db-token", nil)
	req.Header.Set("Authorization", "Bearer sec")
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("req2: expected 200 during cooldown for unexpired held token, got %d (%s)", rec.Code, rec.Body.String())
	}
	if calls.Load() != 1 {
		t.Fatalf("expected 1 upstream call during cooldown, got %d", calls.Load())
	}

	// Request 3 with ?refresh=1 triggers refresh, and a back-to-back ?refresh=1 during debounce serves 200.
	now = now.Add(1 * time.Second)
	for i := 0; i < 2; i++ {
		req = httptest.NewRequest(http.MethodGet, "/supabase/db-token?refresh=1", nil)
		req.Header.Set("Authorization", "Bearer sec")
		rec = httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("refresh %d: expected 200, got %d (%s)", i+1, rec.Code, rec.Body.String())
		}
	}
	if calls.Load() != 2 {
		t.Fatalf("expected debounce to keep upstream refresh calls at 2, got %d", calls.Load())
	}
}

// platform-all#1455: a box with its own monitoring role asks v1.supabase_host_metrics_token for
// the token (host metrics only); a Database Token Access box keeps v1.supabase_db_token_credential.
func TestDBTokenRelayPurpose(t *testing.T) {
	for _, hostOnly := range []bool{false, true} {
		var seen atomic.Value
		seen.Store("")
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			seen.Store(r.URL.Path)
			_ = json.NewEncoder(w).Encode(map[string]any{"status": "ok", "project_ref": "abcdefghijklmnopqrst",
				"access_token": "sbp_tok", "expires_at": time.Now().Add(24 * time.Hour).Format(time.RFC3339)})
		}))
		cfg := config.Config{APIBaseURL: srv.URL, APIToken: "org-api-token", InstanceID: "11111111-1111-1111-1111-111111111111", InstanceSecret: "inst-secret-hex"}
		relay := NewDBTokenRelay(func() (config.Config, error) { return cfg, nil }, slog.New(slog.NewTextHandler(io.Discard, nil)))
		want := "/rpc/supabase_db_token_credential"
		if hostOnly {
			relay.ForHostMetrics()
			want = "/rpc/supabase_host_metrics_token"
		}
		if tok, _, status := relay.Token(context.Background()); tok == "" {
			t.Fatalf("hostOnly=%v: no token, status %s", hostOnly, status)
		}
		if got := seen.Load().(string); got != want {
			t.Fatalf("hostOnly=%v: called %q, want %q", hostOnly, got, want)
		}
		srv.Close()
	}
}

// platform-all#1455: after a scope back-off the host-metrics relay calls Reread so the real relay
// picks up a re-consent's token from the platform, without rotating it; without Reread the relay
// keeps serving its cached token.
func TestDBTokenRelayRereadPicksUpKeptToken(t *testing.T) {
	now := time.Date(2026, 12, 16, 12, 0, 0, 0, time.UTC)
	kept := "sbp_kept_a"
	var rejected atomic.Value
	rejected.Store("")
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if s, ok := body["rejected_token_sha256"].(string); ok {
			rejected.Store(s)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"status": "ok", "project_ref": "abcdefghijklmnopqrst",
			"access_token": kept, "expires_at": now.Add(24 * time.Hour).Format(time.RFC3339)})
	}))
	defer srv.Close()
	cfg := config.Config{APIBaseURL: srv.URL, APIToken: "org-api-token", InstanceID: "11111111-1111-1111-1111-111111111111", InstanceSecret: "inst-secret-hex"}
	relay := NewDBTokenRelay(func() (config.Config, error) { return cfg, nil }, slog.New(slog.NewTextHandler(io.Discard, nil)))
	relay.now = func() time.Time { return now }

	if tok, _, _ := relay.Token(context.Background()); tok != "sbp_kept_a" {
		t.Fatalf("first token %q", tok)
	}
	kept = "sbp_kept_b" // a re-consent: the platform now keeps another token
	now = now.Add(16 * time.Minute)
	if tok, _, _ := relay.Token(context.Background()); tok != "sbp_kept_a" {
		t.Fatalf("without Reread the cached token must be served, got %q", tok)
	}
	relay.Reread()
	if tok, _, _ := relay.Token(context.Background()); tok != "sbp_kept_b" {
		t.Fatalf("after Reread the platform's kept token must be served, got %q", tok)
	}
	if s := rejected.Load().(string); s != "" {
		t.Fatalf("Reread must not rotate the token (rejected_token_sha256 sent)")
	}
	if calls.Load() != 2 {
		t.Fatalf("platform calls %d, want 2", calls.Load())
	}
}

// Rejected for a token the relay no longer holds returns the newer one without a platform call:
// a stale refusal must not rotate the grant's token again.
func TestDBTokenRelayRejectedOlderTokenNoPlatformCall(t *testing.T) {
	now := time.Date(2026, 12, 16, 12, 0, 0, 0, time.UTC)
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		_ = json.NewEncoder(w).Encode(map[string]any{"status": "ok", "project_ref": "abcdefghijklmnopqrst",
			"access_token": "sbp_held", "expires_at": now.Add(24 * time.Hour).Format(time.RFC3339)})
	}))
	defer srv.Close()
	cfg := config.Config{APIBaseURL: srv.URL, APIToken: "org-api-token", InstanceID: "11111111-1111-1111-1111-111111111111", InstanceSecret: "inst-secret-hex"}
	relay := NewDBTokenRelay(func() (config.Config, error) { return cfg, nil }, slog.New(slog.NewTextHandler(io.Discard, nil)))
	relay.now = func() time.Time { return now }
	if tok, _, _ := relay.Token(context.Background()); tok != "sbp_held" {
		t.Fatalf("token %q", tok)
	}
	if tok, _, st := relay.Rejected(context.Background(), sha256Hex("sbp_older")); tok != "sbp_held" || st != "ok" {
		t.Fatalf("Rejected(older) = %q %q, want the held token", tok, st)
	}
	if calls.Load() != 1 {
		t.Fatalf("platform calls %d, want 1 (no rotation for an older token)", calls.Load())
	}
}
