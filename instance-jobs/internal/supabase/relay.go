// Package supabase relays host metrics with a credential held only in memory.
//
// Two upstream paths (platform-all#1455), in this order:
//   - first, the read-only app's OAuth access token (scope Analytics: Read), scraping the
//     Management API endpoint api.supabase.com/v1/projects/<ref>/analytics/endpoints/metrics.
//     DBTokenRelay holds it: the database login's relay on a Database Token Access box, or a
//     ForHostMetrics relay (v1.supabase_host_metrics_token) on a box with its own monitoring role;
//   - only when that path has no data (no read-only grant, or one without Analytics), the
//     project's secret key from v1.supabase_host_metrics_credential (the full-access OAuth app with
//     Secrets: read), scraping <ref>.supabase.co/customer/v1/privileged/metrics, as before.
//
// A connection that has host metrics through the secret key keeps them until it approves the
// read-only app; from then on the secret key is fetched only when the token path has no data
// (for example a 429, a 5xx or no answer).
package supabase

import (
	"bytes"
	"context"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"sync"
	"time"

	"gitlab.com/postgres-ai/postgresai/instance-jobs/internal/config"
	"gitlab.com/postgres-ai/postgresai/instance-jobs/internal/platform"
)

var metricsHost = regexp.MustCompile(`^[a-z]{20}\.supabase\.co$`)

var projectRefPattern = regexp.MustCompile(`^[a-z]{20}$`)

// managementAPI is fixed: the bearer path never takes its URL from the platform or the config.
const managementAPI = "https://api.supabase.com"

// TokenSource is DBTokenRelay as the bearer path sees it.
type TokenSource interface {
	// Token returns the current read-only access token and its project ref, never rotating it.
	Token(ctx context.Context) (token, ref, status string)
	// Reread makes the next Token re-read the platform's kept token (after a re-consent).
	Reread()
	// Rejected is Token after Supabase refused the token with this SHA-256: a newer token when one
	// is held or kept by the platform (another box rotated the grant), else the rejected one rotated.
	Rejected(ctx context.Context, sha string) (token, ref, status string)
}

const (
	// credentialTTL bounds how long a revoked connection or consent keeps
	// working: nothing re-checks the platform while a credential is cached.
	credentialTTL = time.Hour
	// fetchCooldown is consumed by every credential fetch, successful or not.
	fetchCooldown = 5 * time.Minute
	// platformTimeout keeps the credential RPC well inside the scraper's 20 s
	// budget, which the RPC shares with the upstream scrape on a TTL refresh.
	platformTimeout = 10 * time.Second
	// expositionTTL is how long the last upstream exposition is served from
	// memory. The listener is reachable from every compose-network peer, so
	// without it any peer could turn the relay into an upstream scrape loop.
	expositionTTL = 30 * time.Second
	// logInterval throttles repeated log lines for an unchanged status.
	logInterval = time.Hour
	// bearerTimeout keeps one Management API call inside pgai-mon's 20 s scrape timeout, which
	// it may share with a token read from the platform.
	bearerTimeout = 15 * time.Second
	// scrapeBudget bounds a whole scrape (token read, Management API, secret-key fallback) inside
	// pgai-mon's 20 s scrape timeout.
	scrapeBudget = 18 * time.Second
	// rotatedRejectedBackoff: Supabase refused the grant's newer token too. Waiting long keeps the
	// relay from rotating the grant's token (and the database logins with it) over and over. Fixed:
	// the rig's PGAI_SUPABASE_SCOPE_BACKOFF must not change the rotation rate.
	rotatedRejectedBackoff = 15 * time.Minute
	// unreachableBackoff: the Management API did not answer in time; the next
	// scrapes go straight to the secret-key fallback for a while instead of waiting again. Longer
	// than a scrape interval, so one hung call does not recur on every other scrape.
	unreachableBackoff = 5 * time.Minute
	// transportBackoff: the Management API failed fast (refused, reset, DNS).
	transportBackoff = time.Minute
	// scopeBackoff: after Supabase says the token lacks Analytics: Read, scrapes answer empty
	// for this long, then the token is re-read once (the customer may have re-authorized).
	scopeBackoff = 15 * time.Minute
	// rejectedBackoff: after a 401 with no newer token to try.
	rejectedBackoff = time.Minute
	// rateLimitBackoff: after a 429 without a usable Retry-After.
	rateLimitBackoff = time.Minute
	// reportEvery re-sends an unchanged report, so a platform that lost one catches up.
	reportEvery = 6 * time.Hour
	// maxExposition bounds the Management API body held in memory.
	maxExposition = 16 << 20
)

// Relay serializes scrapes and credential fetches to enforce a process-wide
// cooldown, including concurrent requests and negative platform responses.
type Relay struct {
	mu                  sync.Mutex
	load                func() (config.Config, error)
	logger              *slog.Logger
	client              *http.Client
	now                 func() time.Time
	credential          *platform.SupabaseCredential
	credentialFetchedAt time.Time
	status              string
	lastFetch           time.Time
	lastLog             time.Time
	lastLogStatus       string
	// The token path throttles its log lines in its own slot: one scrape can log a status for
	// each path, and a shared slot would let the two displace each other on every scrape.
	tokenLog       time.Time
	tokenLogStatus string
	exposition     []byte
	expositionAt   time.Time

	// Bearer path (platform-all#1455); nil tokens: the box has no Database Token Access.
	tokens       TokenSource
	bearerClient *http.Client
	bearerStatus string    // why the bearer path answers without data, while now < bearerUntil
	bearerUntil  time.Time // back-off end
	bearerSHA    string    // the token the back-off is about; "" = any token
	rereadNext   bool      // re-read the token once the scope back-off ends
	scopeWait    time.Duration
	budget       time.Duration // the whole scrape's deadline (scrapeBudget; shorter in tests)
	report       func(status, tokenSHA string)
	lastReport   string
	lastReportAt time.Time
}

// WithScopeBackoff shortens or lengthens the wait after a scope refusal (test rigs); at least 1 minute.
func (r *Relay) WithScopeBackoff(d time.Duration) *Relay {
	if d >= time.Minute {
		r.scopeWait = d
	}
	return r
}

// WithTokens enables the bearer path with DBTokenRelay's token.
func (r *Relay) WithTokens(t TokenSource) *Relay {
	r.tokens = t
	return r
}

func New(load func() (config.Config, error), logger *slog.Logger) *Relay {
	noRedirect := func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	r := &Relay{load: load, logger: logger, now: time.Now, scopeWait: scopeBackoff, budget: scrapeBudget,
		client:       &http.Client{Timeout: 20 * time.Second, CheckRedirect: noRedirect},
		bearerClient: &http.Client{Timeout: bearerTimeout, CheckRedirect: noRedirect},
	}
	r.report = r.sendReport
	return r
}

// sendReport tells the platform what the bearer path saw. It runs in the background so a slow
// platform never holds a scrape; a lost report is re-sent after reportEvery.
func (r *Relay) sendReport(status, tokenSHA string) {
	cfg, err := r.load()
	if err != nil || cfg.Problem() != "" || cfg.InstanceSecret == "" {
		return
	}
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), platformTimeout)
		defer cancel()
		if platform.NewClient(cfg.APIBaseURL, "", platformTimeout).SupabaseHostMetricsReport(ctx,
			platform.Credentials{APIToken: cfg.APIToken, InstanceID: cfg.InstanceID}, cfg.InstanceSecret, status, tokenSHA) != nil {
			r.logger.Warn("Supabase host metrics: report to the platform failed", "status", status)
		}
	}()
}

// Handler serves GET /supabase/metrics; main starts it only when the feature is on.
func (r *Relay) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /supabase/metrics", r.metrics)
	return mux
}

func validCredential(c *platform.SupabaseCredential) bool {
	u, err := url.Parse(c.MetricsURL)
	return err == nil && u.Scheme == "https" && metricsHost.MatchString(u.Host) &&
		u.Path == "/customer/v1/privileged/metrics" && u.RawPath == "" &&
		u.RawQuery == "" && !u.ForceQuery && u.Fragment == "" && u.User == nil &&
		c.ProjectRef+".supabase.co" == u.Host && c.Username == "service_role" && c.Password != ""
}

// fetchCallsPlatform reports whether fetch would ask the platform now: no usable cached secret key
// and the cooldown has passed.
func (r *Relay) fetchCallsPlatform() bool {
	cached := r.credential != nil && r.now().Sub(r.credentialFetchedAt) < credentialTTL
	return !cached && (r.lastFetch.IsZero() || r.now().Sub(r.lastFetch) >= fetchCooldown)
}

// fetch must be called with mu held. Even failed calls consume the cooldown.
// The RPC runs detached from the scraper's context: a scraper that gives up
// must not burn the cooldown by cancelling a fetch that was going to succeed.
func (r *Relay) fetch(ctx context.Context) {
	if r.credential != nil && r.now().Sub(r.credentialFetchedAt) >= credentialTTL {
		r.credential = nil
	}
	if r.credential != nil || (!r.lastFetch.IsZero() && r.now().Sub(r.lastFetch) < fetchCooldown) {
		return
	}
	r.lastFetch = r.now()
	r.status = "upstream_error"
	cfg, err := r.load()
	if err != nil || cfg.Problem() != "" {
		r.status = "configuration_unavailable"
		return
	}
	// Without it the platform refuses every fetch (platform-all!884).
	if cfg.InstanceSecret == "" {
		r.status = "instance_secret_missing"
		return
	}
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), platformTimeout)
	defer cancel()
	c, err := platform.NewClient(cfg.APIBaseURL, "", platformTimeout).SupabaseHostMetricsCredential(ctx, platform.Credentials{APIToken: cfg.APIToken, InstanceID: cfg.InstanceID}, cfg.InstanceSecret)
	if err != nil {
		return
	}
	switch c.Status {
	case "ok":
		if !validCredential(c) {
			r.status = "invalid_credential"
			return
		}
		r.credential = c
		r.credentialFetchedAt = r.now()
		r.status = "ok"
	case "not_supabase", "consent_needed", "no_key", "upstream_error":
		r.status = c.Status
	}
}

// logStatus must be called with mu held. It logs on every status change and
// otherwise once per logInterval, so a quiet status cannot suppress the next
// actionable one.
func (r *Relay) logStatus(status string, log func()) {
	throttle(r.now(), &r.lastLog, &r.lastLogStatus, status, log)
}

// logTokenStatus is logStatus for the token path.
func (r *Relay) logTokenStatus(status string, log func()) {
	throttle(r.now(), &r.tokenLog, &r.tokenLogStatus, status, log)
}

// throttle runs log unless the same status was logged in this slot within logInterval.
func throttle(now time.Time, at *time.Time, last *string, status string, log func()) {
	if status == *last && !at.IsZero() && now.Sub(*at) < logInterval {
		return
	}
	*at, *last = now, status
	log()
}

func (r *Relay) unavailable(w http.ResponseWriter) {
	r.logStatus(r.status, func() {
		switch r.status {
		case "consent_needed":
			r.logger.Warn("Supabase host metrics need re-authorization: open the Supabase page in the PostgresAI console and click Allow host metrics")
		case "not_supabase":
			r.logger.Debug("Supabase host metrics: not_supabase")
		case "instance_secret_missing":
			r.logger.Warn("Supabase host metrics need instance_secret in .pgwatch-config: re-provision this monitoring instance")
		default:
			r.logger.Warn("Supabase host metrics unavailable", "status", r.status)
		}
	})
	switch r.status {
	case "not_supabase", "consent_needed", "no_key":
		// Not granted or not applicable, not a fault: an empty exposition
		// keeps up=1 with no series, so these boxes carry no down target.
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		return
	}
	http.Error(w, r.status, http.StatusServiceUnavailable)
}

// upstreamError reports the upstream HTTP status only; 0 is a transport error.
func (r *Relay) upstreamError(w http.ResponseWriter, code int) {
	r.logStatus("upstream_http_"+strconv.Itoa(code), func() {
		r.logger.Warn("Supabase host metrics upstream error", "upstream_status", code)
	})
	http.Error(w, "upstream_error", http.StatusBadGateway)
}

// bearerUpstreamError answers a failed Management API call. Like every token-path status, it is
// logged by bearerSettle, only when the secret-key fallback has no data either. A transport error
// (code 0) is "unreachable", the status of the scrapes inside its back-off, so the throttle holds.
func (r *Relay) bearerUpstreamError(w http.ResponseWriter, code int) {
	if c, ok := w.(*capture); ok {
		c.status = "upstream_http_" + strconv.Itoa(code)
		if code == 0 {
			c.status = "unreachable"
		}
	}
	http.Error(w, "upstream_error", http.StatusBadGateway)
}

func (r *Relay) serve(w http.ResponseWriter, body []byte) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	// On a mid-stream failure, abort the HTTP response so the scraper cannot
	// accept a truncated exposition as a successful collection.
	if _, err := w.Write(body); err != nil {
		panic(http.ErrAbortHandler)
	}
}

func (r *Relay) metrics(w http.ResponseWriter, req *http.Request) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.exposition != nil && r.now().Sub(r.expositionAt) < expositionTTL {
		r.serve(w, r.exposition)
		return
	}
	r.exposition = nil
	// One deadline for the whole scrape (token read, Management API, secret-key fallback), inside
	// pgai-mon's 20 s scrape timeout: the mutex is held throughout.
	ctx, cancel := context.WithTimeout(req.Context(), r.budget)
	defer cancel()
	req = req.WithContext(ctx)
	// The read-only token first (Analytics: Read); the project's secret key only when the token
	// path has no data (no read-only grant, or one without Analytics) (platform-all#1455).
	var tokenAnswer *capture
	if r.tokens != nil {
		tokenAnswer = &capture{header: http.Header{}}
		r.bearer(tokenAnswer, req)
		if tokenAnswer.served() {
			tokenAnswer.replay(w)
			return
		}
	}
	if tokenAnswer != nil && r.fetchCallsPlatform() && !budgetFor(req.Context(), platformTimeout) {
		// The token path used the budget and no secret key is cached: a platform call now would
		// outlast pgai-mon's scrape. A cached key still serves with the time that is left.
		r.bearerSettle(tokenAnswer)
		tokenAnswer.replay(w)
		return
	}
	r.fetch(req.Context())
	// Neither path has data: the token path's status is logged and a missing scope reported.
	fail := func(code int) {
		if tokenAnswer != nil {
			r.bearerSettle(tokenAnswer)
		}
		r.upstreamError(w, code)
	}
	for attempt := 0; attempt < 2; attempt++ {
		if r.credential == nil {
			if tokenAnswer != nil {
				// Neither path has data: the token path's answer stands, and only now is its
				// status logged and a missing scope reported (the secret key may have served).
				r.bearerSettle(tokenAnswer)
				tokenAnswer.replay(w)
				return
			}
			r.unavailable(w)
			return
		}
		c := r.credential
		upstream, err := http.NewRequestWithContext(req.Context(), http.MethodGet, c.MetricsURL, nil)
		if err != nil {
			fail(0)
			return
		}
		upstream.SetBasicAuth(c.Username, c.Password)
		resp, err := r.client.Do(upstream)
		if err != nil {
			fail(0)
			return
		}
		if resp.StatusCode == 401 || resp.StatusCode == 403 {
			resp.Body.Close()
			r.credential = nil
			r.status = "credential_rejected"
			if attempt == 0 && (!r.fetchCallsPlatform() || budgetFor(req.Context(), platformTimeout)) {
				r.fetch(req.Context())
				continue
			}
		} else if resp.StatusCode == http.StatusOK {
			var buf bytes.Buffer
			_, err = io.Copy(&buf, resp.Body)
			resp.Body.Close()
			if err != nil {
				// A truncated upstream body must not be cached or relayed.
				fail(0)
				return
			}
			r.exposition, r.expositionAt = buf.Bytes(), r.now()
			r.serve(w, r.exposition)
			return
		} else {
			resp.Body.Close()
		}
		fail(resp.StatusCode)
		return
	}
}

// budgetFor reports whether the scrape's deadline leaves room for a call of length d.
func budgetFor(ctx context.Context, d time.Duration) bool {
	dl, ok := ctx.Deadline()
	return !ok || time.Until(dl) > d
}

// capture holds the token path's answer until the relay knows whether to send it or fall back.
type capture struct {
	header http.Header
	code   int
	body   bytes.Buffer
	status string // the token path's status when it had no data
	scope  string // the sha256 of a token Supabase refused for the missing Analytics scope
}

func (c *capture) Header() http.Header         { return c.header }
func (c *capture) Write(b []byte) (int, error) { return c.body.Write(b) }
func (c *capture) WriteHeader(code int)        { c.code = code }

// served: the token path relayed series.
func (c *capture) served() bool { return (c.code == 0 || c.code == http.StatusOK) && c.body.Len() > 0 }

func (c *capture) replay(w http.ResponseWriter) {
	for k, v := range c.header {
		w.Header()[k] = v
	}
	if c.code != 0 {
		w.WriteHeader(c.code)
	}
	w.Write(c.body.Bytes())
}

// emptyExposition keeps up=1 with no series: not granted or not applicable is not a fault.
func emptyExposition(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
}

// hostFamilies keeps only the node_* families (all the host rules read) from the Management API
// exposition, which also carries Postgres, pooler and auth series.
func hostFamilies(body []byte) []byte {
	var out bytes.Buffer
	for _, line := range bytes.SplitAfter(body, []byte("\n")) {
		if bytes.HasPrefix(line, []byte("node_")) || bytes.HasPrefix(line, []byte("# HELP node_")) || bytes.HasPrefix(line, []byte("# TYPE node_")) {
			out.Write(line)
		}
	}
	return out.Bytes()
}

// maybeReport sends a status on change, or again after reportEvery. Must be called with mu held.
func (r *Relay) maybeReport(status, tokenSHA string) {
	key := status + "/" + tokenSHA
	if key == r.lastReport && r.now().Sub(r.lastReportAt) < reportEvery {
		return
	}
	r.lastReport, r.lastReportAt = key, r.now()
	r.report(status, tokenSHA)
}

func (r *Relay) backoff(status, tokenSHA string, d time.Duration) {
	r.bearerStatus, r.bearerSHA, r.bearerUntil = status, tokenSHA, r.now().Add(d)
}

// bearerUnavailable answers a scrape the bearer path cannot serve now. Must be called with mu
// held. The status is logged (and a missing scope reported) by bearerSettle, only when the
// secret-key fallback has no data either.
func (r *Relay) bearerUnavailable(w http.ResponseWriter, status string) {
	if c, ok := w.(*capture); ok {
		c.status = status
	}
	switch status {
	case "scope_missing", "forbidden", "token_consent_needed", "token_not_supabase", "no_host_series":
		emptyExposition(w)
		return
	}
	http.Error(w, status, http.StatusServiceUnavailable)
}

// bearerSettle logs the token path's status and reports a missing scope, once the relay knows the
// secret-key fallback has no data. Must be called with mu held.
func (r *Relay) bearerSettle(c *capture) {
	if c.scope != "" {
		r.maybeReport("scope_missing", c.scope)
	}
	status := c.status
	if status == "" {
		return
	}
	r.logTokenStatus("bearer_"+status, func() {
		switch status {
		case "scope_missing":
			r.logger.Warn("Supabase host metrics need Analytics: Read: open this instance in the PostgresAI console and click Re-authorize Database Token Access")
		case "token_consent_needed", "token_not_supabase", "forbidden", "no_host_series":
			r.logger.Info("Supabase host metrics (read-only token) unavailable", "status", status)
		default:
			r.logger.Warn("Supabase host metrics (read-only token) unavailable", "status", status)
		}
	})
}

// bearer scrapes the Management API metrics endpoint with the read-only token. Must be called
// with mu held.
func (r *Relay) bearer(w http.ResponseWriter, req *http.Request) {
	ctx := req.Context()
	if r.now().Before(r.bearerUntil) {
		current := ""
		if r.bearerSHA != "" {
			tok, _, _ := r.tokens.Token(ctx)
			current = sha256Hex(tok)
		}
		// A back-off about one token ends early when DBTokenRelay holds another one.
		if r.bearerSHA == "" || current == r.bearerSHA || current == "" {
			r.bearerUnavailable(w, r.bearerStatus)
			return
		}
	}
	if r.rereadNext {
		r.rereadNext = false
		r.tokens.Reread()
	}
	r.bearerStatus, r.bearerUntil, r.bearerSHA = "", time.Time{}, ""
	tok, ref, status := r.tokens.Token(ctx)
	if tok == "" {
		switch status {
		case "consent_needed", "not_supabase":
			r.bearerUnavailable(w, "token_"+status)
		default:
			// Boot race or a platform hiccup: DBTokenRelay has no token yet.
			r.bearerUnavailable(w, "token_pending")
		}
		return
	}
	if !projectRefPattern.MatchString(ref) {
		r.bearerUnavailable(w, "invalid_project_ref")
		return
	}
	for attempt := 0; attempt < 2; attempt++ {
		sha := sha256Hex(tok)
		upstream, err := http.NewRequestWithContext(ctx, http.MethodGet, managementAPI+"/v1/projects/"+ref+"/analytics/endpoints/metrics", nil)
		if err != nil {
			r.bearerUpstreamError(w, 0)
			return
		}
		upstream.Header.Set("Authorization", "Bearer "+tok)
		resp, err := r.bearerClient.Do(upstream)
		if err != nil {
			var ne net.Error
			switch {
			case ctx.Err() != nil: // our own deadline, or pgai-mon hung up: not Supabase's fault
			case errors.As(err, &ne) && ne.Timeout():
				r.backoff("unreachable", "", unreachableBackoff)
			default: // refused, reset, DNS: cost the scrape no time
				r.backoff("unreachable", "", transportBackoff)
			}
			r.bearerUpstreamError(w, 0)
			return
		}
		switch resp.StatusCode {
		case http.StatusOK:
			body, err := io.ReadAll(io.LimitReader(resp.Body, maxExposition+1))
			resp.Body.Close()
			if err != nil || len(body) > maxExposition {
				// A truncated or oversized body must not be cached or relayed.
				r.bearerUpstreamError(w, 0)
				return
			}
			families := hostFamilies(body)
			if len(families) == 0 {
				// A 200 without host series is no data: not "ok", and the secret key may have some.
				r.bearerUnavailable(w, "no_host_series")
				return
			}
			r.exposition, r.expositionAt = families, r.now()
			r.maybeReport("ok", sha)
			r.serve(w, r.exposition)
			return
		case http.StatusUnauthorized:
			resp.Body.Close()
			// Another box may have rotated the shared grant's token: retry once with a newer one.
			// No time left for the platform call: the short wait below retries soon.
			if attempt == 0 && budgetFor(ctx, platformTimeout) {
				if next, _, _ := r.tokens.Rejected(ctx, sha); next != "" && sha256Hex(next) != sha {
					tok = next
					continue
				}
			}
			wait := rejectedBackoff
			if attempt == 1 {
				// The newer token was refused too: not another box's rotation. Waiting long keeps the
				// relay from rotating the grant's token (and the database logins with it) every minute.
				wait = rotatedRejectedBackoff
			}
			r.backoff("token_rejected", sha, wait)
			r.bearerUnavailable(w, "token_rejected")
			return
		case http.StatusForbidden:
			msg, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
			resp.Body.Close()
			if bytes.Contains(msg, []byte("analytics_logs_read")) {
				r.backoff("scope_missing", sha, r.scopeWait)
				r.rereadNext = true
				if c, ok := w.(*capture); ok {
					c.scope = sha // reported by bearerSettle, unless the secret key serves
				}
				r.bearerUnavailable(w, "scope_missing")
				return
			}
			r.backoff("forbidden", sha, r.scopeWait)
			r.bearerUnavailable(w, "forbidden")
			return
		case http.StatusTooManyRequests:
			wait := rateLimitBackoff
			if secs, err := strconv.Atoi(resp.Header.Get("Retry-After")); err == nil && secs > 0 && secs <= 3600 {
				wait = time.Duration(secs) * time.Second
			}
			resp.Body.Close()
			r.backoff("rate_limited", "", wait)
			r.bearerUnavailable(w, "rate_limited")
			return
		default:
			resp.Body.Close()
			r.bearerUpstreamError(w, resp.StatusCode)
			return
		}
	}
}
