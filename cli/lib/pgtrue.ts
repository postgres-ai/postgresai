/**
 * `pgai pgtrue` (alias `pgai true`): submit PostgreSQL articles to pgTrue for
 * verification, check order status, and list orders.
 *
 * Talks exclusively to Console PostgREST RPCs:
 * - `pgtrue_preflight`
 * - `pgtrue_promo_validate`
 * - `pgtrue_order_create`
 * - `pgtrue_checkout_create`
 * - `pgtrue_order_status`
 * - `pgtrue_orders_list`
 */

import type { Command } from "commander";
import { spawn } from "child_process";
import { randomUUID } from "crypto";
import * as config from "./config";
import { callDeployRpc, type ApiParams } from "./deploy";
import { confirm, type DeployCliDeps } from "./deploy-commands";
import { jsonOutput } from "./deploy-surface";
import { configOrgIdForBody, getActiveOrgScope, listOrgs, resolveOrgIdForBody } from "./org-scope";
import { HttpRequestTimeoutError, HttpStatusError } from "./util";

export const DEFAULT_PRICE_CENTS = 6400;
export const DEFAULT_CURRENCY = "USD";
export const PUBLIC_REPORT_BASE_URL = "https://pgtrue.postgres.ai/shared/brief/";
export const STRIPE_CHECKOUT_PREFIX = "https://checkout.stripe.com/";
export const TERMINAL_PHASES = new Set(["delivered", "refunded", "cancelled"]);
export const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

const FAST_POLL_MS = 5_000;
const FAST_POLL_WINDOW_MS = 120_000;
const SLOW_POLL_MS = 30_000;
const TRANSIENT_POLL_BACKOFF_MS = 30_000;
const MAX_CONSECUTIVE_POLL_ERRORS = 5;

export interface PgtruePublicReportRef {
  brief_uuid: string;
  grade?: string | null;
}

export interface PgtruePreflightResult {
  eligible?: boolean;
  reason?: string | null;
  price_cents?: number | null;
  currency?: string | null;
  in_progress?: boolean;
  public_report?: PgtruePublicReportRef | null;
  report_url?: string | null;
  existing_report_url?: string | null;
  message?: string | null;
  [key: string]: unknown;
}

export interface PgtruePromoValidateResult {
  valid: boolean;
  code?: string | null;
  promotion_code_id?: string | null;
  percent_off?: number | null;
  amount_cents?: number | null;
  final_amount_cents?: number | null;
  discount_description?: string | null;
  error?: string | null;
  currency?: string | null;
  [key: string]: unknown;
}

export interface PgtrueOrderSnapshot {
  id: string;
  canonical_url: string;
  billing_state: string;
  fulfillment_state: string;
  amount_cents: number;
  currency: string;
  created_at: string;
  delivery_deadline?: string | null;
  order_id?: string;
  phase?: string | null;
  report_url?: string | null;
  [key: string]: unknown;
}

export type PgtrueOrderCreateResult = PgtrueOrderSnapshot;

export interface PgtrueCheckoutCreateResult {
  order_id: string;
  attempt_id?: string | null;
  session_id?: string | null;
  checkout_url: string;
  amount_cents?: number | null;
  currency?: string | null;
  [key: string]: unknown;
}

export interface PgtrueOrderStatusCheckout {
  open: boolean;
  url: string | null;
}

export interface PgtrueOrderStatus {
  order_id?: string;
  id?: string;
  phase?: string | null;
  billing_state?: string | null;
  fulfillment_state?: string | null;
  amount_cents?: number | null;
  currency?: string | null;
  canonical_url?: string | null;
  created_at?: string | null;
  delivery_deadline?: string | null;
  checkout?: PgtrueOrderStatusCheckout | null;
  run_status?: string | null;
  report_url?: string | null;
  url?: string | null;
  article_url?: string | null;
  checkout_url?: string | null;
  error?: string | null;
  message?: string | null;
  [key: string]: unknown;
}

export interface PgtrueOrdersListResponse {
  rows: PgtrueOrderSnapshot[];
}

export function validateArticleUrl(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed.startsWith("https://")) {
    throw new Error(`Article URL must start with https:// (got '${trimmed}').`);
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error(`Invalid article URL: '${trimmed}'.`);
  }
  if (parsed.protocol !== "https:" || !parsed.hostname) {
    throw new Error(`Article URL must be a valid https:// URL (got '${trimmed}').`);
  }
  return trimmed;
}

export function validateOrderId(raw: string): string {
  const trimmed = raw.trim();
  if (!UUID_RE.test(trimmed)) {
    throw new Error(`Invalid order ID '${raw}': expected a UUID (e.g. 11111111-2222-3333-4444-555555555555).`);
  }
  return trimmed;
}

export function validateCheckoutUrl(raw: unknown): string {
  if (typeof raw !== "string" || !raw.startsWith(STRIPE_CHECKOUT_PREFIX)) {
    throw new Error(`Unexpected checkout URL from platform (expected ${STRIPE_CHECKOUT_PREFIX}...).`);
  }
  return raw;
}

export function buildPublicReportUrl(briefUuid: string): string {
  return `${PUBLIC_REPORT_BASE_URL}${briefUuid}`;
}

export function orderPhase(s: {
  phase?: string | null;
  billing_state?: string | null;
  fulfillment_state?: string | null;
  status?: string | null;
}): string {
  if (typeof s.phase === "string" && s.phase.trim()) {
    return s.phase.trim().toLowerCase();
  }
  const billing = typeof s.billing_state === "string" ? s.billing_state.trim().toLowerCase() : "";
  const fulfillment = typeof s.fulfillment_state === "string" ? s.fulfillment_state.trim().toLowerCase() : "";

  if (billing === "expired") {
    return "cancelled";
  }
  if (billing === "refund_pending" || billing === "refunded" || billing === "cancelled") {
    return billing;
  }
  if (fulfillment === "queued" || fulfillment === "running" || fulfillment === "delivered") {
    return fulfillment;
  }
  if (billing === "credit_redeemed" && fulfillment === "failed") {
    return "cancelled";
  }
  if (billing === "paid" || billing === "credit_redeemed") {
    return "confirming_payment";
  }
  return "awaiting_payment";
}

export function isTerminalPhase(phase: string): boolean {
  return TERMINAL_PHASES.has(phase.toLowerCase());
}

export function formatUsd(cents: number, currency = DEFAULT_CURRENCY): string {
  const code = (currency || DEFAULT_CURRENCY).toUpperCase();
  return `$${(cents / 100).toFixed(2)} ${code}`;
}

export function resolveEffectivePrice(
  baseCents: number,
  promo?: PgtruePromoValidateResult,
  currency = DEFAULT_CURRENCY,
): { finalCents: number; display: string } {
  if (!promo) {
    return { finalCents: baseCents, display: formatUsd(baseCents, currency) };
  }
  const original = typeof promo.amount_cents === "number" ? promo.amount_cents : baseCents;
  let finalCents: number;
  if (typeof promo.final_amount_cents === "number") {
    finalCents = Math.max(0, promo.final_amount_cents);
  } else if (typeof promo.percent_off === "number") {
    finalCents = Math.max(0, Math.round((original * (100 - promo.percent_off)) / 100));
  } else {
    finalCents = original;
  }

  if (finalCents === 0 || promo.percent_off === 100) {
    return { finalCents: 0, display: `${formatUsd(0, currency)} (100% off)` };
  }
  if (typeof promo.percent_off === "number" && promo.percent_off > 0) {
    return { finalCents, display: `${formatUsd(finalCents, currency)} (${promo.percent_off}% off)` };
  }
  if (typeof promo.discount_description === "string" && promo.discount_description.trim()) {
    return { finalCents, display: `${formatUsd(finalCents, currency)} (${promo.discount_description.trim()})` };
  }
  return { finalCents, display: formatUsd(finalCents, currency) };
}

export function unwrapOrdersList(
  raw: PgtrueOrdersListResponse | PgtrueOrderSnapshot[] | null | undefined,
): PgtrueOrderSnapshot[] {
  if (Array.isArray(raw)) return raw;
  if (raw && typeof raw === "object" && Array.isArray(raw.rows)) return raw.rows;
  return [];
}

export function buildResumeCommand(orderId: string): string {
  const scope = getActiveOrgScope();
  const orgFlag =
    scope?.source === "--org" && scope.alias
      ? ` --org ${scope.alias}`
      : scope?.source === "--org-id" && scope.id !== undefined
        ? ` --org-id ${scope.id}`
        : "";
  return `npx pgai pgtrue status ${orderId}${orgFlag} --watch`;
}

export async function resolvePgtrueOrgId(api: ApiParams): Promise<number> {
  const scope = getActiveOrgScope() ?? { source: "token" as const };
  const cfg = config.readConfig();
  const fallbackOrgId = configOrgIdForBody(api.apiKey, cfg.orgId);

  const resolved = await resolveOrgIdForBody({
    scope,
    apiKey: api.apiKey,
    apiBaseUrl: api.apiBaseUrl,
    fallbackOrgId,
    debug: api.debug,
  });
  if (resolved !== undefined) return resolved;

  const orgs = await listOrgs({
    apiKey: api.apiKey,
    apiBaseUrl: api.apiBaseUrl,
    debug: api.debug,
  });
  if (orgs.length === 1) return orgs[0].org_id;
  if (orgs.length > 1) {
    throw new Error("Multiple organizations are accessible with this token. Pass --org <alias> or --org-id <id>.");
  }
  throw new Error("Could not resolve organization id. Pass --org <alias> or --org-id <id>, or run 'pgai orgs'.");
}

function openInBrowser(url: string): void {
  const openCommand =
    process.platform === "darwin"
      ? "open"
      : process.platform === "win32"
        ? "start"
        : "xdg-open";
  const child = spawn(openCommand, [url], { detached: true, stdio: "ignore" });
  child.on("error", () => {
    // URL is already printed for manual use.
  });
  child.unref();
}

function pollIntervalMs(elapsedMs: number): number {
  const override = Number.parseInt(process.env.PGAI_PGTRUE_POLL_MS ?? "", 10);
  if (Number.isFinite(override) && override > 0) return override;
  return elapsedMs < FAST_POLL_WINDOW_MS ? FAST_POLL_MS : SLOW_POLL_MS;
}

function transientBackoffMs(): number {
  const override = Number.parseInt(process.env.PGAI_PGTRUE_POLL_MS ?? "", 10);
  if (Number.isFinite(override) && override > 0) return override;
  return TRANSIENT_POLL_BACKOFF_MS;
}

function isTransientPollError(err: unknown): boolean {
  if (err instanceof HttpStatusError) {
    return err.status >= 500 || err.status === 429 || err.status === 408;
  }
  if (err instanceof HttpRequestTimeoutError) {
    return true;
  }
  if (err instanceof Error) {
    return err.message !== "API key is required";
  }
  return false;
}

function sleepCancellable(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const onAbort = () => {
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

async function pollOrderStatus(
  api: ApiParams,
  orderId: string,
  opts: { isJson: boolean; initialPhase?: string; resumeCommand?: string },
): Promise<{ status: PgtrueOrderStatus | null; interrupted: boolean }> {
  const startedAt = Date.now();
  const resumeCommand = opts.resumeCommand ?? buildResumeCommand(orderId);
  let lastPhase = opts.initialPhase ? opts.initialPhase.toLowerCase() : "";
  let latest: PgtrueOrderStatus | null = null;
  let interrupted = false;
  let consecutiveErrors = 0;

  const ac = new AbortController();
  const onSigint = () => {
    interrupted = true;
    ac.abort();
  };
  process.on("SIGINT", onSigint);

  try {
    while (!interrupted) {
      try {
        latest = await callDeployRpc<PgtrueOrderStatus>(
          api,
          "pgtrue_order_status",
          { order_id: orderId },
          "pgTrue order status",
        );
        consecutiveErrors = 0;
      } catch (err) {
        if (!isTransientPollError(err)) {
          throw err;
        }
        consecutiveErrors += 1;
        const msg = err instanceof Error ? err.message : String(err);
        if (consecutiveErrors >= MAX_CONSECUTIVE_POLL_ERRORS) {
          throw new Error(
            `Stopped polling after ${consecutiveErrors} consecutive transient errors (${msg}).\nResume anytime with:\n  ${resumeCommand}`,
          );
        }
        if (!opts.isJson) {
          console.error(
            `Transient error checking status (${consecutiveErrors}/${MAX_CONSECUTIVE_POLL_ERRORS}): ${msg}. Retrying...`,
          );
        }
        await sleepCancellable(transientBackoffMs(), ac.signal);
        continue;
      }

      const phase = orderPhase(latest);
      if (phase !== lastPhase) {
        lastPhase = phase;
        if (!opts.isJson) {
          console.error(`Status: ${phase}`);
        }
      }
      if (isTerminalPhase(phase)) {
        return { status: latest, interrupted: false };
      }
      const delay = pollIntervalMs(Date.now() - startedAt);
      await sleepCancellable(delay, ac.signal);
    }
  } finally {
    process.off("SIGINT", onSigint);
  }

  console.error(`\nStopped watching. Resume anytime with:\n  ${resumeCommand}`);
  return { status: latest, interrupted: true };
}

export function displayAmountCents(order: {
  billing_state?: string | null;
  amount_cents?: number | null;
}): number | null {
  const billing = typeof order.billing_state === "string" ? order.billing_state.trim().toLowerCase() : "";
  if (billing === "credit_redeemed") {
    return 0;
  }
  return typeof order.amount_cents === "number" ? order.amount_cents : null;
}

export function formatStatusHuman(s: PgtrueOrderStatus, fallbackOrderId?: string): string {
  const orderId = s.order_id ?? s.id ?? fallbackOrderId ?? "";
  const phase = orderPhase(s);
  const articleUrl = s.canonical_url ?? s.url ?? s.article_url;
  const openCheckoutUrl = s.checkout?.open && s.checkout?.url ? s.checkout.url : s.checkout_url;
  const amountCents = displayAmountCents(s);
  const lines: string[] = [
    `Order ID: ${orderId}`,
    `Phase:    ${phase}`,
  ];
  if (articleUrl) lines.push(`URL:      ${articleUrl}`);
  if (amountCents !== null) {
    lines.push(`Amount:   ${formatUsd(amountCents, s.currency ?? DEFAULT_CURRENCY)}`);
  }
  if (s.run_status) lines.push(`Run:      ${s.run_status}`);
  if (s.report_url) lines.push(`Report:   ${s.report_url}`);
  if (openCheckoutUrl && !isTerminalPhase(phase)) lines.push(`Checkout: ${openCheckoutUrl}`);
  if (s.created_at) lines.push(`Created:  ${s.created_at}`);
  if (s.delivery_deadline) lines.push(`Deadline: ${s.delivery_deadline}`);
  if (s.error) lines.push(`Error:    ${s.error}`);
  else if (s.message) lines.push(`Note:     ${s.message}`);
  return lines.join("\n");
}

export function formatOrdersTable(orders: PgtrueOrderSnapshot[]): string {
  if (orders.length === 0) return "No pgTrue orders found.";
  const rows = orders.map((o) => {
    const amountCents = displayAmountCents(o);
    return {
      id: String(o.id ?? o.order_id ?? ""),
      phase: orderPhase(o),
      amount: amountCents !== null ? formatUsd(amountCents, o.currency ?? DEFAULT_CURRENCY) : "-",
      created: o.created_at ? String(o.created_at).slice(0, 19).replace("T", " ") : "-",
      url: String(o.canonical_url ?? o.report_url ?? "-"),
    };
  });
  const idW = Math.max("ORDER ID".length, ...rows.map((r) => r.id.length));
  const phaseW = Math.max("PHASE".length, ...rows.map((r) => r.phase.length));
  const amountW = Math.max("AMOUNT".length, ...rows.map((r) => r.amount.length));
  const createdW = Math.max("CREATED".length, ...rows.map((r) => r.created.length));
  const header = `${"ORDER ID".padEnd(idW)}  ${"PHASE".padEnd(phaseW)}  ${"AMOUNT".padEnd(amountW)}  ${"CREATED".padEnd(createdW)}  URL`;
  const body = rows.map(
    (r) =>
      `${r.id.padEnd(idW)}  ${r.phase.padEnd(phaseW)}  ${r.amount.padEnd(amountW)}  ${r.created.padEnd(createdW)}  ${r.url}`,
  );
  return [header, ...body].join("\n");
}

function parseLimit(raw: string | undefined): number {
  if (raw === undefined) return 20;
  const n = Number(raw.trim());
  if (!/^\s*\d+\s*$/.test(raw) || !Number.isInteger(n) || n < 1 || n > 100) {
    throw new Error(`--limit must be an integer between 1 and 100 (got '${raw}').`);
  }
  return n;
}

export interface PgtrueSubmitOptions {
  coupon?: string;
  open?: boolean;
  wait?: boolean;
  watch?: boolean;
  yes?: boolean;
  idempotencyKey?: string;
  json?: boolean;
  debug?: boolean;
}

export function registerPgtrueCommands(program: Command, deps: DeployCliDeps): void {
  const isTty = (): boolean =>
    deps.isTty
      ? deps.isTty()
      : !!process.stdin.isTTY && !!process.stdout.isTTY && !process.env.CI && process.env.TERM !== "dumb";

  const pgtrue = deps
    .withOrgOptions(program.command("pgtrue"))
    .alias("true")
    .enablePositionalOptions()
    .description("submit a PostgreSQL article to pgTrue for verification, or check order status")
    .argument("[url]", "HTTPS URL of the PostgreSQL article to verify")
    .option("--coupon <code>", "apply a promo/discount coupon code (validated before checkout)")
    .option("--no-open", "do not automatically open the Stripe Checkout URL in a browser")
    .option("--no-wait", "return immediately after printing Order ID and Checkout URL instead of polling")
    .option("--watch", "poll until the order reaches a terminal phase (even in --json or non-TTY mode)")
    .option("--yes", "confirm public-report publication and pricing terms non-interactively")
    .option("--idempotency-key <uuid>", "caller-supplied idempotency key (defaults to a random UUID)")
    .option("--json", "JSON output")
    .option("--debug", "print HTTP requests (secrets masked)")
    .action(async (rawUrl: string | undefined, opts: PgtrueSubmitOptions) => {
      if (!rawUrl) {
        pgtrue.outputHelp();
        process.exitCode = 1;
        return;
      }

      const emitJson = jsonOutput(opts.json);
      try {
        const url = validateArticleUrl(rawUrl);
        const api = deps.resolveApi(!!opts.debug);

        // 1. Preflight check: short-circuit if an existing public report exists or URL is ineligible.
        const preflight = await callDeployRpc<PgtruePreflightResult>(
          api,
          "pgtrue_preflight",
          { url },
          "pgTrue preflight",
        );
        const briefUuid = preflight?.public_report?.brief_uuid ?? null;
        const reportGrade = preflight?.public_report?.grade ?? null;
        const existingReportUrl = briefUuid
          ? buildPublicReportUrl(briefUuid)
          : (preflight?.existing_report_url ?? preflight?.report_url ?? null);
        if (existingReportUrl || preflight?.eligible === false) {
          const payload = {
            existing_report: Boolean(existingReportUrl),
            eligible: preflight?.eligible ?? false,
            in_progress: Boolean(preflight?.in_progress),
            url,
            report_url: existingReportUrl,
            ...(briefUuid ? { brief_uuid: briefUuid } : {}),
            ...(reportGrade !== null ? { grade: reportGrade } : {}),
            reason: preflight?.reason ?? preflight?.message ?? null,
          };
          if (emitJson) {
            deps.printResult(payload, true);
          } else if (existingReportUrl) {
            console.log(`A public pgTrue report already exists for this article (no charge):\n  ${existingReportUrl}`);
            if (reportGrade) {
              console.log(`  Grade: ${reportGrade}`);
            }
          } else {
            console.log(payload.reason ?? "This article is not eligible for a new pgTrue order (no charge).");
          }
          process.exitCode = 0;
          return;
        }

        // 2. Resolve numeric org_id for promo validation and order creation.
        const orgId = await resolvePgtrueOrgId(api);

        // 3. Validate coupon if supplied; fail fast if invalid (never silently charge $64).
        const basePriceCents =
          typeof preflight?.price_cents === "number" ? preflight.price_cents : DEFAULT_PRICE_CENTS;
        const baseCurrency = preflight?.currency ?? DEFAULT_CURRENCY;
        let coupon: string | undefined;
        let promo: PgtruePromoValidateResult | undefined;
        if (opts.coupon !== undefined) {
          coupon = opts.coupon.trim();
          if (!coupon) {
            throw new Error("--coupon must not be empty.");
          }
          promo = await callDeployRpc<PgtruePromoValidateResult>(
            api,
            "pgtrue_promo_validate",
            { promo_code: coupon, org_id: orgId },
            "pgTrue promo validation",
          );
          if (!promo?.valid) {
            const reason = promo?.error ?? `Invalid coupon code '${coupon}'.`;
            throw new Error(reason);
          }
        }

        const price = resolveEffectivePrice(basePriceCents, promo, promo?.currency ?? baseCurrency);

        // 4. Confirm public-report consent and pricing terms.
        if (!opts.yes) {
          if (!isTty()) {
            throw new Error(
              "Confirmation required: pgTrue publishes the resulting verification report publicly. " +
                "Re-run with --yes in non-interactive mode to confirm public report publication.",
            );
          }
          console.error(`Article:  ${url}`);
          console.error(`Price:    ${price.display}`);
          console.error("Policy:   The resulting pgTrue verification report will be published publicly.");
          console.error("Terms:    Delivery within 24 hours; full refund if not delivered within 24 hours.");
          const ok = await confirm("Confirm public report publication and proceed to checkout? [y/N] ");
          if (!ok) {
            console.error("Cancelled.");
            process.exitCode = 1;
            return;
          }
        }

        // 5. Create order.
        const idempotencyKey = opts.idempotencyKey?.trim() || randomUUID();
        const created = await callDeployRpc<PgtrueOrderCreateResult>(
          api,
          "pgtrue_order_create",
          {
            url,
            org_id: orgId,
            consent_version: "v1",
            public_report_consent: true,
            idempotency_key: idempotencyKey,
          },
          "pgTrue order creation",
        );
        const orderId = created?.id ?? created?.order_id;
        if (!orderId) {
          throw new Error("Platform did not return an order id from pgtrue_order_create.");
        }

        // 6. Create Stripe checkout session.
        const resolvedPromoCode = promo?.code?.trim() || coupon;
        const checkout = await callDeployRpc<PgtrueCheckoutCreateResult>(
          api,
          "pgtrue_checkout_create",
          {
            order_id: orderId,
            ...(resolvedPromoCode ? { promo_code: resolvedPromoCode } : {}),
          },
          "pgTrue checkout creation",
        );
        const checkoutUrl = validateCheckoutUrl(checkout?.checkout_url);
        const currency = checkout?.currency ?? created?.currency ?? baseCurrency;
        const initialPhase = orderPhase(created);
        const resumeCommand = buildResumeCommand(orderId);

        if (!emitJson) {
          console.log(`Order ID:     ${orderId}`);
          console.log(`Price:        ${price.display}`);
          console.log(`Checkout URL: ${checkoutUrl}`);
        }

        // 7. Auto-open browser only on interactive TTY when allowed.
        if (isTty() && opts.open !== false && !emitJson && !process.env.CI) {
          openInBrowser(checkoutUrl);
        }

        // 8. Return checkout descriptor immediately on --no-wait, --json, or non-TTY unless --watch is set.
        const shouldPoll = opts.wait !== false && (opts.watch === true || (!emitJson && isTty()));
        if (!shouldPoll) {
          if (emitJson) {
            deps.printResult(
              {
                order_id: orderId,
                url: created.canonical_url ?? url,
                checkout_url: checkoutUrl,
                price_cents: price.finalCents,
                currency,
                phase: initialPhase,
                resume_command: resumeCommand,
                ...(resolvedPromoCode ? { promo_code: resolvedPromoCode } : {}),
              },
              true,
            );
          } else {
            console.log(`Follow status: ${resumeCommand}`);
          }
          process.exitCode = 0;
          return;
        }

        // 9. Poll until terminal phase.
        const { status: finalStatus, interrupted } = await pollOrderStatus(api, orderId, {
          isJson: emitJson,
          initialPhase,
          resumeCommand,
        });

        if (interrupted) {
          process.exitCode = 130;
          return;
        }

        const finalPhase = finalStatus ? orderPhase(finalStatus) : initialPhase;
        if (emitJson) {
          deps.printResult(
            {
              order_id: orderId,
              url: finalStatus?.canonical_url ?? created.canonical_url ?? url,
              checkout_url: checkoutUrl,
              phase: finalPhase,
              report_url: finalStatus?.report_url ?? null,
              price_cents: price.finalCents,
              currency: finalStatus?.currency ?? currency,
              ...(resolvedPromoCode ? { promo_code: resolvedPromoCode } : {}),
            },
            true,
          );
        } else if (finalStatus?.report_url) {
          console.log(`Report URL:   ${finalStatus.report_url}`);
        } else {
          console.log(`Final phase:  ${finalPhase}`);
        }
        process.exitCode = 0;
      } catch (err) {
        console.error(err instanceof Error ? err.message : String(err));
        process.exitCode = 1;
      }
    });

  deps
    .withOrgOptions(pgtrue.command("status <order-id>"))
    .description("show status of a pgTrue verification order")
    .option("--watch", "poll until the order reaches a terminal phase")
    .option("--json", "JSON output")
    .option("--debug", "print HTTP requests (secrets masked)")
    .action(async (rawOrderId: string, opts: { watch?: boolean; json?: boolean; debug?: boolean }) => {
      let orderId: string;
      try {
        orderId = validateOrderId(rawOrderId);
      } catch (err) {
        console.error(err instanceof Error ? err.message : String(err));
        process.exitCode = 2;
        return;
      }

      const parentOpts = pgtrue.opts() as PgtrueSubmitOptions;
      const watch = Boolean(opts.watch ?? parentOpts.watch);
      const emitJson = jsonOutput(opts.json ?? parentOpts.json);
      const debug = Boolean(opts.debug ?? parentOpts.debug);
      try {
        const api = deps.resolveApi(debug);
        if (watch) {
          const { status: finalStatus, interrupted } = await pollOrderStatus(api, orderId, {
            isJson: emitJson,
            resumeCommand: buildResumeCommand(orderId),
          });
          if (interrupted) {
            process.exitCode = 130;
            return;
          }
          if (emitJson) {
            deps.printResult(finalStatus, true);
          } else if (finalStatus) {
            console.log(formatStatusHuman(finalStatus, orderId));
          }
          process.exitCode = 0;
          return;
        }

        const status = await callDeployRpc<PgtrueOrderStatus>(
          api,
          "pgtrue_order_status",
          { order_id: orderId },
          "pgTrue order status",
        );
        if (emitJson) {
          deps.printResult(status, true);
        } else {
          console.log(formatStatusHuman(status, orderId));
        }
        process.exitCode = 0;
      } catch (err) {
        console.error(err instanceof Error ? err.message : String(err));
        process.exitCode = 1;
      }
    });

  deps
    .withOrgOptions(pgtrue.command("list"))
    .description("list pgTrue verification orders for the organization")
    .option("--limit <n>", "maximum number of orders to list (1-100, default: 20)")
    .option("--json", "JSON output")
    .option("--debug", "print HTTP requests (secrets masked)")
    .action(async (opts: { limit?: string; json?: boolean; debug?: boolean }) => {
      const parentOpts = pgtrue.opts() as PgtrueSubmitOptions;
      const emitJson = jsonOutput(opts.json ?? parentOpts.json);
      const debug = Boolean(opts.debug ?? parentOpts.debug);
      try {
        const limit = parseLimit(opts.limit);
        const api = deps.resolveApi(debug);
        const orgId = await resolvePgtrueOrgId(api);
        const response = await callDeployRpc<PgtrueOrdersListResponse | PgtrueOrderSnapshot[]>(
          api,
          "pgtrue_orders_list",
          { org_id: orgId, limit },
          "pgTrue orders list",
        );
        const list = unwrapOrdersList(response).map((row) => ({
          ...row,
          phase: orderPhase(row),
        }));
        if (emitJson) {
          deps.printResult(list, true);
        } else {
          console.log(formatOrdersTable(list));
        }
        process.exitCode = 0;
      } catch (err) {
        console.error(err instanceof Error ? err.message : String(err));
        process.exitCode = 1;
      }
    });
}
