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

export const DEFAULT_PRICE_CENTS = 6400;
export const STRIPE_CHECKOUT_PREFIX = "https://checkout.stripe.com/";
export const TERMINAL_PHASES = new Set(["delivered", "refunded", "cancelled"]);

const FAST_POLL_MS = 5_000;
const FAST_POLL_WINDOW_MS = 120_000;
const SLOW_POLL_MS = 30_000;

export interface PgtruePreflightResult {
  eligible?: boolean;
  report_url?: string | null;
  existing_report_url?: string | null;
  reason?: string | null;
  message?: string | null;
  price_cents?: number | null;
  currency?: string | null;
  [key: string]: unknown;
}

export interface PgtruePromoValidateResult {
  valid: boolean;
  promo_code?: string | null;
  discount_percent?: number | null;
  discount_cents?: number | null;
  original_price_cents?: number | null;
  final_price_cents?: number | null;
  currency?: string | null;
  error?: string | null;
  message?: string | null;
  reason?: string | null;
  [key: string]: unknown;
}

export interface PgtrueOrderCreateResult {
  order_id?: string;
  id?: string;
  phase?: string | null;
  status?: string | null;
  [key: string]: unknown;
}

export interface PgtrueCheckoutCreateResult {
  checkout_url: string;
  session_id?: string | null;
  order_id?: string | null;
  [key: string]: unknown;
}

export interface PgtrueOrderStatus {
  order_id?: string;
  id?: string;
  url?: string | null;
  article_url?: string | null;
  phase?: string | null;
  status?: string | null;
  report_url?: string | null;
  checkout_url?: string | null;
  price_cents?: number | null;
  final_price_cents?: number | null;
  currency?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
  delivered_at?: string | null;
  error?: string | null;
  message?: string | null;
  [key: string]: unknown;
}

export interface PgtrueOrderSummary {
  order_id?: string;
  id?: string;
  url?: string | null;
  article_url?: string | null;
  phase?: string | null;
  status?: string | null;
  report_url?: string | null;
  created_at?: string | null;
  [key: string]: unknown;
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

export function validateCheckoutUrl(raw: unknown): string {
  if (typeof raw !== "string" || !raw.startsWith(STRIPE_CHECKOUT_PREFIX)) {
    throw new Error(`Unexpected checkout URL from platform (expected ${STRIPE_CHECKOUT_PREFIX}...).`);
  }
  return raw;
}

export function orderPhase(s: { phase?: string | null; status?: string | null }): string {
  return String(s.phase ?? s.status ?? "unknown").toLowerCase();
}

export function isTerminalPhase(phase: string): boolean {
  return TERMINAL_PHASES.has(phase.toLowerCase());
}

export function formatUsd(cents: number): string {
  return `$${(cents / 100).toFixed(2)} USD`;
}

export function resolveEffectivePrice(
  baseCents: number,
  promo?: PgtruePromoValidateResult,
): { finalCents: number; display: string } {
  if (!promo) {
    return { finalCents: baseCents, display: formatUsd(baseCents) };
  }
  const original = typeof promo.original_price_cents === "number" ? promo.original_price_cents : baseCents;
  let finalCents: number;
  if (typeof promo.final_price_cents === "number") {
    finalCents = Math.max(0, promo.final_price_cents);
  } else if (typeof promo.discount_percent === "number") {
    finalCents = Math.max(0, Math.round((original * (100 - promo.discount_percent)) / 100));
  } else if (typeof promo.discount_cents === "number") {
    finalCents = Math.max(0, original - promo.discount_cents);
  } else {
    finalCents = original;
  }

  if (finalCents === 0 || promo.discount_percent === 100) {
    return { finalCents: 0, display: "$0.00 (100% off)" };
  }
  if (typeof promo.discount_percent === "number" && promo.discount_percent > 0) {
    return { finalCents, display: `${formatUsd(finalCents)} (${promo.discount_percent}% off)` };
  }
  return { finalCents, display: formatUsd(finalCents) };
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
  opts: { isJson: boolean; initialPhase?: string },
): Promise<{ status: PgtrueOrderStatus | null; interrupted: boolean }> {
  const startedAt = Date.now();
  let lastPhase = opts.initialPhase ? opts.initialPhase.toLowerCase() : "";
  let latest: PgtrueOrderStatus | null = null;
  let interrupted = false;

  const ac = new AbortController();
  const onSigint = () => {
    interrupted = true;
    ac.abort();
  };
  process.on("SIGINT", onSigint);

  try {
    while (!interrupted) {
      latest = await callDeployRpc<PgtrueOrderStatus>(
        api,
        "pgtrue_order_status",
        { order_id: orderId },
        "pgTrue order status",
      );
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

  console.error(`\nStopped watching. Resume anytime with:\n  npx pgai pgtrue status ${orderId} --watch`);
  return { status: latest, interrupted: true };
}

export function formatStatusHuman(s: PgtrueOrderStatus, fallbackOrderId?: string): string {
  const orderId = s.order_id ?? s.id ?? fallbackOrderId ?? "";
  const phase = orderPhase(s);
  const articleUrl = s.url ?? s.article_url;
  const lines: string[] = [
    `Order ID: ${orderId}`,
    `Phase:    ${phase}`,
  ];
  if (articleUrl) lines.push(`URL:      ${articleUrl}`);
  if (s.report_url) lines.push(`Report:   ${s.report_url}`);
  if (s.checkout_url && !isTerminalPhase(phase)) lines.push(`Checkout: ${s.checkout_url}`);
  if (s.created_at) lines.push(`Created:  ${s.created_at}`);
  if (s.delivered_at) lines.push(`Delivered:${" "}${s.delivered_at}`);
  if (s.error) lines.push(`Error:    ${s.error}`);
  else if (s.message) lines.push(`Note:     ${s.message}`);
  return lines.join("\n");
}

export function formatOrdersTable(orders: PgtrueOrderSummary[]): string {
  if (orders.length === 0) return "No pgTrue orders found.";
  const rows = orders.map((o) => ({
    id: String(o.order_id ?? o.id ?? ""),
    phase: orderPhase(o),
    created: o.created_at ? String(o.created_at).slice(0, 19).replace("T", " ") : "-",
    url: String(o.report_url ?? o.url ?? o.article_url ?? "-"),
  }));
  const idW = Math.max("ORDER ID".length, ...rows.map((r) => r.id.length));
  const phaseW = Math.max("PHASE".length, ...rows.map((r) => r.phase.length));
  const createdW = Math.max("CREATED".length, ...rows.map((r) => r.created.length));
  const header = `${"ORDER ID".padEnd(idW)}  ${"PHASE".padEnd(phaseW)}  ${"CREATED".padEnd(createdW)}  URL`;
  const body = rows.map(
    (r) => `${r.id.padEnd(idW)}  ${r.phase.padEnd(phaseW)}  ${r.created.padEnd(createdW)}  ${r.url}`,
  );
  return [header, ...body].join("\n");
}

function parseLimit(raw: string | undefined): number {
  if (raw === undefined) return 20;
  const n = Number(raw.trim());
  if (!/^\s*\d+\s*$/.test(raw) || !Number.isInteger(n) || n < 1 || n > 1000) {
    throw new Error(`--limit must be an integer between 1 and 1000 (got '${raw}').`);
  }
  return n;
}

export interface PgtrueSubmitOptions {
  coupon?: string;
  open?: boolean;
  wait?: boolean;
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
        const existingReportUrl = preflight?.existing_report_url ?? preflight?.report_url ?? null;
        if (existingReportUrl || preflight?.eligible === false) {
          const payload = {
            existing_report: Boolean(existingReportUrl),
            eligible: preflight?.eligible ?? false,
            url,
            report_url: existingReportUrl,
            message: preflight?.message ?? preflight?.reason ?? null,
          };
          if (emitJson) {
            deps.printResult(payload, true);
          } else if (existingReportUrl) {
            console.log(`A public pgTrue report already exists for this article (no charge):\n  ${existingReportUrl}`);
          } else {
            console.log(payload.message ?? "This article is not eligible for a new pgTrue order (no charge).");
          }
          process.exitCode = 0;
          return;
        }

        // 2. Resolve numeric org_id for promo validation and order creation.
        const orgId = await resolvePgtrueOrgId(api);

        // 3. Validate coupon if supplied; fail fast if invalid (never silently charge $64).
        const basePriceCents =
          typeof preflight?.price_cents === "number" ? preflight.price_cents : DEFAULT_PRICE_CENTS;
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
            const reason = promo?.error ?? promo?.message ?? promo?.reason ?? `Invalid coupon code '${coupon}'.`;
            throw new Error(reason);
          }
        }

        const price = resolveEffectivePrice(basePriceCents, promo);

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
        const orderId = created?.order_id ?? created?.id;
        if (!orderId) {
          throw new Error("Platform did not return an order_id from pgtrue_order_create.");
        }

        // 6. Create Stripe checkout session.
        const checkout = await callDeployRpc<PgtrueCheckoutCreateResult>(
          api,
          "pgtrue_checkout_create",
          {
            order_id: orderId,
            ...(coupon ? { promo_code: coupon } : {}),
          },
          "pgTrue checkout creation",
        );
        const checkoutUrl = validateCheckoutUrl(checkout?.checkout_url);

        if (!emitJson) {
          console.log(`Order ID:     ${orderId}`);
          console.log(`Price:        ${price.display}`);
          console.log(`Checkout URL: ${checkoutUrl}`);
        }

        // 7. Auto-open browser only on interactive TTY when allowed.
        if (isTty() && opts.open !== false && !opts.json && !process.env.CI) {
          openInBrowser(checkoutUrl);
        }

        // 8. Return immediately if --no-wait.
        if (opts.wait === false) {
          if (emitJson) {
            deps.printResult(
              {
                order_id: orderId,
                url,
                checkout_url: checkoutUrl,
                phase: orderPhase(created),
                price_cents: price.finalCents,
                ...(coupon ? { promo_code: coupon } : {}),
              },
              true,
            );
          } else {
            console.log(`Follow status: npx pgai pgtrue status ${orderId} --watch`);
          }
          process.exitCode = 0;
          return;
        }

        // 9. Poll until terminal phase.
        const { status: finalStatus, interrupted } = await pollOrderStatus(api, orderId, {
          isJson: emitJson,
          initialPhase: created.phase ?? created.status ?? undefined,
        });

        if (interrupted) {
          process.exitCode = 130;
          return;
        }

        const finalPhase = finalStatus ? orderPhase(finalStatus) : orderPhase(created);
        if (emitJson) {
          deps.printResult(
            {
              order_id: orderId,
              url,
              checkout_url: checkoutUrl,
              phase: finalPhase,
              report_url: finalStatus?.report_url ?? null,
              price_cents: price.finalCents,
              ...(coupon ? { promo_code: coupon } : {}),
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
    .action(async (orderId: string, opts: { watch?: boolean; json?: boolean; debug?: boolean }) => {
      const emitJson = jsonOutput(opts.json);
      try {
        const api = deps.resolveApi(!!opts.debug);
        if (opts.watch) {
          const { status: finalStatus, interrupted } = await pollOrderStatus(api, orderId, { isJson: emitJson });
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
    .option("--limit <n>", "maximum number of orders to list (default: 20)")
    .option("--json", "JSON output")
    .option("--debug", "print HTTP requests (secrets masked)")
    .action(async (opts: { limit?: string; json?: boolean; debug?: boolean }) => {
      const emitJson = jsonOutput(opts.json);
      try {
        const limit = parseLimit(opts.limit);
        const api = deps.resolveApi(!!opts.debug);
        const orgId = await resolvePgtrueOrgId(api);
        const orders = await callDeployRpc<PgtrueOrderSummary[]>(
          api,
          "pgtrue_orders_list",
          { org_id: orgId, limit },
          "pgTrue orders list",
        );
        const list = Array.isArray(orders) ? orders : [];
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
