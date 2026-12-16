package supabase

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"time"

	"gitlab.com/postgres-ai/postgresai/instance-jobs/internal/config"
	"gitlab.com/postgres-ai/postgresai/instance-jobs/internal/platform"
)

const (
	// dbTokenRefreshMargin refreshes proactively before the 24h access token
	// expires (kept strictly below platform-all's 30m rotation window so clock
	// skew never causes a loop against an unrotated token).
	dbTokenRefreshMargin = 25 * time.Minute
	// dbTokenMaxCache bounds how long a revoked connection keeps serving a cached
	// token before re-checking the platform.
	dbTokenMaxCache = time.Hour
	// dbTokenRefreshDebounce serializes concurrent ?refresh=1 bursts across
	// workers so one expiry never triggers repeated refresh-token rotations.
	dbTokenRefreshDebounce   = 30 * time.Second
	dbTokenTransientCooldown = 20 * time.Second
	// dbTokenBootWindow: for this long after the relay's first platform fetch, and
	// only until its first token, a not_supabase answer is retried after
	// dbTokenTransientCooldown instead of fetchCooldown. A new box asks before the
	// platform marks it active. The window restarts with the process.
	dbTokenBootWindow = 15 * time.Minute
)

// DBTokenRelay serves GET /supabase/db-token with bearer-token authentication and, in process,
// the host-metrics relay (Token, Rejected, Reread), holding the Supabase OAuth access token
// strictly in memory (never on disk). A ForHostMetrics relay is not mounted on /supabase/db-token.
type DBTokenRelay struct {
	mu     sync.Mutex
	load   func() (config.Config, error)
	logger *slog.Logger
	// purpose: "" = the database login (Database Token Access boxes); "host_metrics" = a box with
	// its own monitoring role that holds the token only for the host-metrics relay.
	purpose string
	now     func() time.Time
	token   string
	// ref is the Supabase project the token's grant covers, kept and cleared with token.
	ref string
	// stale makes the next fetch re-read the platform's kept token (never rotating it), e.g.
	// after the host-metrics relay saw the token lack a scope the customer may have granted since.
	stale         bool
	expiresAt     time.Time
	fetchedAt     time.Time
	status        string
	lastFetch     time.Time
	lastRefresh   time.Time
	lastLog       time.Time
	lastLogStatus string
	// firstFetch: the first platform fetch, which starts dbTokenBootWindow.
	firstFetch time.Time
}

func NewDBTokenRelay(load func() (config.Config, error), logger *slog.Logger) *DBTokenRelay {
	return &DBTokenRelay{load: load, logger: logger, now: time.Now}
}

// ForHostMetrics makes the relay fetch the token from v1.supabase_host_metrics_token, for host
// metrics only; it must not be registered as the database login (platform-all#1455).
func (r *DBTokenRelay) ForHostMetrics() *DBTokenRelay {
	r.purpose = "host_metrics"
	return r
}

// Register mounts GET /supabase/db-token onto mux.
func (r *DBTokenRelay) Register(mux *http.ServeMux) {
	mux.HandleFunc("GET /supabase/db-token", r.serveToken)
}

func (r *DBTokenRelay) Handler() http.Handler {
	mux := http.NewServeMux()
	r.Register(mux)
	return mux
}

func bearerMatch(header, secret string) bool {
	if secret == "" {
		return false
	}
	const prefix = "Bearer "
	if !strings.HasPrefix(header, prefix) {
		return false
	}
	got := header[len(prefix):]
	if len(got) != len(secret) {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(got), []byte(secret)) == 1
}

func sha256Hex(s string) string {
	if s == "" {
		return ""
	}
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func (r *DBTokenRelay) tokenFreshLocked(now time.Time) bool {
	if r.token == "" {
		return false
	}
	if !r.fetchedAt.IsZero() && now.Sub(r.fetchedAt) >= dbTokenMaxCache {
		return false
	}
	if !r.expiresAt.IsZero() && !now.Add(dbTokenRefreshMargin).Before(r.expiresAt) {
		return false
	}
	return true
}

// bootRaceLocked: not_supabase before the first token, inside dbTokenBootWindow. A new box
// asks before the platform marks it active; the 5-minute cooldown would hold its first
// login back up to that long after the deploy finished.
func (r *DBTokenRelay) bootRaceLocked(now time.Time) bool {
	return r.status == "not_supabase" && r.fetchedAt.IsZero() && now.Sub(r.firstFetch) < dbTokenBootWindow
}

func (r *DBTokenRelay) tokenUnexpiredLocked(now time.Time) bool {
	if r.token == "" {
		return false
	}
	if !r.expiresAt.IsZero() && !now.Before(r.expiresAt) {
		return false
	}
	return true
}

func (r *DBTokenRelay) logStatusLocked(status string, fn func()) {
	now := r.now()
	if status == r.lastLogStatus && !r.lastLog.IsZero() && now.Sub(r.lastLog) < logInterval {
		return
	}
	r.lastLog, r.lastLogStatus = now, status
	fn()
}

func (r *DBTokenRelay) serveToken(w http.ResponseWriter, req *http.Request) {
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Content-Type", "application/json")

	r.mu.Lock()
	defer r.mu.Unlock()

	cfg, err := r.load()
	// Fail closed if PGAI_SUPABASE_DB_TOKEN_SECRET is unset or does not match.
	// This keeps compose-network peers without the secret (e.g. Grafana) from
	// ever reading the org-wide Supabase OAuth access token.
	if !bearerMatch(req.Header.Get("Authorization"), cfg.SupabaseDBTokenSecret) {
		if cfg.SupabaseDBTokenSecret == "" {
			r.logStatusLocked("secret_unset", func() {
				r.logger.Warn("Supabase DB token relay: PGAI_SUPABASE_DB_TOKEN_SECRET is unset; refusing requests")
			})
		}
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"status":"unauthorized"}`))
		return
	}

	status, ok := r.obtainLocked(req.Context(), cfg, err, req.URL.Query().Get("refresh") == "1")
	if ok {
		r.writeToken(w)
		return
	}
	r.writeUnavailable(w, status)
}

// Token hands the host-metrics relay (same process) the current access token and its project
// ref. It never rotates the token: a rotation would revoke the token pgai-mon logs in with.
// status is "ok" when token is set, else why there is none.
func (r *DBTokenRelay) Token(ctx context.Context) (token, ref, status string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	cfg, err := r.load()
	status, ok := r.obtainLocked(ctx, cfg, err, false)
	if !ok {
		return "", "", status
	}
	return r.token, r.ref, "ok"
}

// Rejected serves the host-metrics relay after Supabase refused the token with this SHA-256, the
// way ?refresh=1 serves pgai-mon: the platform hands out the grant's newer token when another box
// rotated it, else rotates the rejected one (debounced, as for pgai-mon).
func (r *DBTokenRelay) Rejected(ctx context.Context, sha string) (token, ref, status string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.token != "" && sha256Hex(r.token) != sha {
		return r.token, r.ref, "ok" // already holds a newer token
	}
	cfg, err := r.load()
	status, ok := r.obtainLocked(ctx, cfg, err, true)
	if !ok {
		return "", "", status
	}
	return r.token, r.ref, "ok"
}

// Reread makes the next fetch re-read the platform's kept token without rotating it (the fetch
// cooldowns still apply).
func (r *DBTokenRelay) Reread() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.stale = true
}

// obtainLocked must be called with mu held. It reports whether r.token can be served now and,
// when it cannot, the status to report. It fetches from the platform under the cooldowns.
func (r *DBTokenRelay) obtainLocked(ctx context.Context, cfg config.Config, cfgErr error, forceRefresh bool) (string, bool) {
	now := r.now()

	transient := r.status == "upstream_error" || r.status == "invalid_credential"
	if !transient && !forceRefresh && !r.stale && r.tokenFreshLocked(now) {
		return "ok", true
	}

	if !transient && forceRefresh && !r.lastRefresh.IsZero() && now.Sub(r.lastRefresh) < dbTokenRefreshDebounce {
		if r.tokenUnexpiredLocked(now) {
			return "ok", true
		}
		return r.status, false
	}

	// Back off briefly on a failed fetch, including forced refresh requests.
	// Terminal statuses and successful near-expiry fetches retain the longer cooldown,
	// except not_supabase before the first token inside the boot window (bootRaceLocked).
	cooldown := fetchCooldown
	if transient || r.bootRaceLocked(now) {
		cooldown = dbTokenTransientCooldown
	}
	if !r.lastFetch.IsZero() && now.Sub(r.lastFetch) < cooldown {
		if r.status == "ok" && r.tokenUnexpiredLocked(now) && !forceRefresh {
			return "ok", true
		}
		if !forceRefresh || transient || r.status == "consent_needed" || r.status == "not_supabase" {
			return r.status, false
		}
	}

	if cfgErr != nil || cfg.Problem() != "" {
		// Do NOT consume the 5m fetchCooldown on startup config races: .pgwatch-config
		// may still be written right after compose starts.
		return "configuration_unavailable", false
	}
	if cfg.InstanceSecret == "" {
		// Same: never burn 5m cooldown while provisioning is delivering instance_secret.
		return "instance_secret_missing", false
	}

	// Retry a failed rotation with the same rejected token, even on a regular scrape.
	rejectedSHA := ""
	if forceRefresh || (transient && r.lastRefresh.Equal(r.lastFetch)) {
		rejectedSHA = sha256Hex(r.token)
		r.lastRefresh = now
	}
	r.lastFetch = now
	if r.firstFetch.IsZero() {
		r.firstFetch = now
	}
	r.status = "upstream_error"

	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), platformTimeout)
	defer cancel()
	c, callErr := platform.NewClient(cfg.APIBaseURL, "", platformTimeout).SupabaseDBTokenCredential(
		ctx,
		platform.Credentials{APIToken: cfg.APIToken, InstanceID: cfg.InstanceID},
		cfg.InstanceSecret,
		rejectedSHA,
		r.purpose,
	)
	if callErr != nil {
		return r.status, false
	}

	switch c.Status {
	case "ok":
		if strings.TrimSpace(c.AccessToken) == "" {
			r.status = "invalid_credential"
			return r.status, false
		}
		var exp time.Time
		if c.ExpiresAt != "" {
			if parsed, parseErr := time.Parse(time.RFC3339, c.ExpiresAt); parseErr == nil {
				exp = parsed
			}
		}
		r.token = c.AccessToken
		r.ref = c.ProjectRef
		r.stale = false
		r.expiresAt = exp
		r.fetchedAt = r.now()
		r.status = "ok"
		return "ok", true
	case "not_supabase", "consent_needed", "upstream_error":
		if c.Status == "consent_needed" || c.Status == "not_supabase" {
			r.token = ""
			r.ref = ""
			r.expiresAt = time.Time{}
		}
		r.status = c.Status
		return r.status, false
	default:
		r.status = "upstream_error"
		return r.status, false
	}
}

func (r *DBTokenRelay) writeToken(w http.ResponseWriter) {
	resp := struct {
		Token     string `json:"token"`
		ExpiresAt string `json:"expires_at,omitempty"`
	}{
		Token: r.token,
	}
	if !r.expiresAt.IsZero() {
		resp.ExpiresAt = r.expiresAt.UTC().Format(time.RFC3339)
	}
	w.WriteHeader(http.StatusOK)
	_ = json.NewEncoder(w).Encode(resp)
}

func (r *DBTokenRelay) writeUnavailable(w http.ResponseWriter, status string) {
	if status == "" {
		status = "upstream_error"
	}
	r.logStatusLocked(status, func() {
		switch status {
		case "not_supabase":
			r.logger.Debug("Supabase DB token: not_supabase")
		case "consent_needed":
			r.logger.Info("Supabase DB token: consent_needed (reconnect Supabase in Console)")
		default:
			r.logger.Warn("Supabase DB token unavailable", "status", status)
		}
	})
	w.WriteHeader(http.StatusServiceUnavailable)
	_ = json.NewEncoder(w).Encode(map[string]string{"status": status})
}
