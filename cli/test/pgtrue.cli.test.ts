import { describe, test, expect } from "bun:test";
import { resolve } from "path";
import { mkdtempSync } from "fs";
import { tmpdir } from "os";
import { orderPhase, formatOrdersTable, formatStatusHuman } from "../lib/pgtrue";

async function runCli(args: string[], env: Record<string, string>) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  const proc = Bun.spawn([process.execPath, cliPath, ...args], {
    env: { ...process.env, CI: "1", PGAI_NO_FEEDBACK_TIP: "1", PGAI_PGTRUE_POLL_MS: "10", ...env },
    stdout: "pipe",
    stderr: "pipe",
    stdin: "ignore",
  });
  const [status, stdout, stderr] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ]);
  return { status, stdout, stderr };
}

async function runTty(args: string[], env: Record<string, string>) {
  const cliPath = resolve(import.meta.dir, "..", "bin", "postgres-ai.ts");
  let out = "";
  const proc = Bun.spawn([process.execPath, cliPath, ...args], {
    env: { ...process.env, PGAI_NO_FEEDBACK_TIP: "1", PGAI_PGTRUE_POLL_MS: "10", CI: "", ...env },
    terminal: {
      cols: 200,
      rows: 60,
      data(_t, bytes) {
        out += new TextDecoder().decode(bytes);
      },
    },
  });
  const status = await proc.exited;
  return { status, screen: out.replace(/\x1b\[[0-9;?]*[A-Za-z]/g, "").replace(/\r/g, "") };
}

type Body = Record<string, unknown>;

const ORDER_UUID = "11111111-2222-4333-8444-555555555555";
const ORDER_UUID_2 = "22222222-3333-4444-8555-666666666666";
const BRIEF_UUID = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee";
const ARTICLE_URL = "https://postgres.example/post";

interface StatusStep {
  status?: number;
  body: Body;
}

interface FakePgtrueOpts {
  orgs?: Array<{ org_id: number; alias: string; name: string; is_active: boolean }>;
  preflight?: Body;
  promo?: Body | ((body: Body) => Body);
  orderCreate?: Body;
  checkoutCreate?: Body;
  statusSequence?: Array<Body | StatusStep>;
  ordersList?: { rows: Body[] } | Body[];
}

function startFakeApi(opts: FakePgtrueOpts = {}) {
  const calls: { fn: string; body: Body; headers: Record<string, string> }[] = [];
  let statusCallIndex = 0;

  const json = (b: unknown, status = 200) =>
    new Response(JSON.stringify(b), { status, headers: { "Content-Type": "application/json" } });

  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(req) {
      const fn = new URL(req.url).pathname.split("/rpc/")[1] ?? "";
      const body = (req.method === "POST" ? await req.json().catch(() => ({})) : {}) as Body;
      calls.push({ fn, body, headers: Object.fromEntries(req.headers.entries()) });

      switch (fn) {
        case "orgs_list":
          return json(
            opts.orgs ?? [
              { org_id: 5225, alias: "acme", name: "Acme", is_active: true },
            ],
          );
        case "pgtrue_preflight":
          return json({
            eligible: true,
            price_cents: 6400,
            currency: "USD",
            in_progress: false,
            public_report: null,
            ...opts.preflight,
          });
        case "pgtrue_promo_validate": {
          const reply =
            typeof opts.promo === "function"
              ? opts.promo(body)
              : (opts.promo ?? {
                  valid: true,
                  code: "FRIENDS100",
                  promotion_code_id: "promo_123",
                  percent_off: 100,
                  amount_cents: 6400,
                  final_amount_cents: 0,
                  discount_description: "100% off",
                  error: null,
                });
          return json(reply);
        }
        case "pgtrue_order_create":
          return json({
            id: ORDER_UUID,
            canonical_url: ARTICLE_URL,
            billing_state: "pending_payment",
            fulfillment_state: "not_started",
            amount_cents: 6400,
            currency: "USD",
            created_at: "2026-12-17T05:00:00Z",
            delivery_deadline: "2026-12-18T05:00:00Z",
            ...opts.orderCreate,
          });
        case "pgtrue_checkout_create":
          return json({
            order_id: body.order_id ?? ORDER_UUID,
            attempt_id: "att_123",
            session_id: "cs_test_123",
            checkout_url: "https://checkout.stripe.com/c/pay/cs_test_123",
            amount_cents: body.promo_code === "FRIENDS100" ? 0 : 6400,
            currency: "USD",
            ...opts.checkoutCreate,
          });
        case "pgtrue_order_status": {
          const seq: Array<Body | StatusStep> = opts.statusSequence ?? [
            {
              order_id: body.order_id ?? ORDER_UUID,
              phase: "verifying",
              billing_state: "paid",
              fulfillment_state: "verifying",
              amount_cents: 6400,
              currency: "USD",
              canonical_url: ARTICLE_URL,
              created_at: "2026-12-17T05:00:00Z",
              delivery_deadline: "2026-12-18T05:00:00Z",
              checkout: { open: false, url: null },
              run_status: "running",
              report_url: null,
            },
            {
              order_id: body.order_id ?? ORDER_UUID,
              phase: "delivered",
              billing_state: "paid",
              fulfillment_state: "delivered",
              amount_cents: 6400,
              currency: "USD",
              canonical_url: ARTICLE_URL,
              created_at: "2026-12-17T05:00:00Z",
              delivery_deadline: "2026-12-18T05:00:00Z",
              checkout: { open: false, url: null },
              run_status: "completed",
              report_url: `https://pgtrue.postgres.ai/shared/brief/${BRIEF_UUID}`,
            },
          ];
          const item = seq[Math.min(statusCallIndex, seq.length - 1)];
          statusCallIndex++;
          if ("body" in item && typeof item.body === "object" && item.body !== null && ("status" in item || Object.keys(item).length === 1)) {
            const step = item as StatusStep;
            return json(step.body, step.status ?? 200);
          }
          return json(item);
        }
        case "pgtrue_orders_list":
          return json(
            opts.ordersList ?? {
              rows: [
                {
                  id: ORDER_UUID,
                  canonical_url: ARTICLE_URL,
                  billing_state: "paid",
                  fulfillment_state: "delivered",
                  amount_cents: 6400,
                  currency: "USD",
                  created_at: "2026-12-17T05:00:00Z",
                  delivery_deadline: "2026-12-18T05:00:00Z",
                },
                {
                  id: ORDER_UUID_2,
                  canonical_url: "https://postgres.example/post-2",
                  billing_state: "pending_payment",
                  fulfillment_state: "not_started",
                  amount_cents: 6400,
                  currency: "USD",
                  created_at: "2026-12-17T06:00:00Z",
                  delivery_deadline: null,
                },
              ],
            },
          );
        default:
          return new Response("not found", { status: 404 });
      }
    },
  });

  const env = {
    XDG_CONFIG_HOME: mkdtempSync(resolve(tmpdir(), "pgai-pgtrue-test-")),
    PGAI_API_KEY: "test-key",
    PGAI_API_BASE_URL: `http://127.0.0.1:${server.port}/api/general`,
  };
  return { env, calls, stop: () => server.stop(true) };
}

describe("pgai pgtrue", () => {
  test("--json / piped stdout returns checkout descriptor immediately without hanging", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        ["pgtrue", ARTICLE_URL, "--org-id", "5225", "--yes", "--no-open", "--json"],
        api.env,
      );
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout);
      expect(out).toEqual({
        order_id: ORDER_UUID,
        url: ARTICLE_URL,
        checkout_url: "https://checkout.stripe.com/c/pay/cs_test_123",
        price_cents: 6400,
        currency: "USD",
        phase: "awaiting_payment",
        resume_command: `npx pgai pgtrue status ${ORDER_UUID} --org-id 5225 --watch`,
      });

      expect(api.calls.map((c) => c.fn)).toEqual([
        "pgtrue_preflight",
        "pgtrue_order_create",
        "pgtrue_checkout_create",
      ]);

      const orderCall = api.calls.find((c) => c.fn === "pgtrue_order_create")!;
      expect(orderCall.body.url).toBe(ARTICLE_URL);
      expect(orderCall.body.org_id).toBe(5225);
      expect(orderCall.body.consent_version).toBe("v1");
      expect(orderCall.body.public_report_consent).toBe(true);
      expect(typeof orderCall.body.idempotency_key).toBe("string");
      expect((orderCall.body.idempotency_key as string).length).toBeGreaterThan(10);
      expect(orderCall.headers["x-pgai-org-id"]).toBe("5225");

      const checkoutCall = api.calls.find((c) => c.fn === "pgtrue_checkout_create")!;
      expect(checkoutCall.body).toEqual({ order_id: ORDER_UUID });
    } finally {
      api.stop();
    }
  });

  test("submit with --watch polls to delivered even in --json mode", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        ["pgtrue", ARTICLE_URL, "--org-id", "5225", "--yes", "--no-open", "--watch", "--json"],
        api.env,
      );
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout);
      expect(out).toEqual({
        order_id: ORDER_UUID,
        url: ARTICLE_URL,
        checkout_url: "https://checkout.stripe.com/c/pay/cs_test_123",
        phase: "delivered",
        report_url: `https://pgtrue.postgres.ai/shared/brief/${BRIEF_UUID}`,
        price_cents: 6400,
        currency: "USD",
      });

      expect(api.calls.map((c) => c.fn)).toEqual([
        "pgtrue_preflight",
        "pgtrue_order_create",
        "pgtrue_checkout_create",
        "pgtrue_order_status",
        "pgtrue_order_status",
      ]);
    } finally {
      api.stop();
    }
  });

  test("submit with --no-wait and --org alias includes --org in resume_command and honors --idempotency-key", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        [
          "pgtrue",
          ARTICLE_URL,
          "--org",
          "acme",
          "--yes",
          "--no-open",
          "--no-wait",
          "--idempotency-key",
          "11111111-2222-3333-4444-555555555555",
          "--json",
        ],
        api.env,
      );
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout);
      expect(out.order_id).toBe(ORDER_UUID);
      expect(out.checkout_url).toBe("https://checkout.stripe.com/c/pay/cs_test_123");
      expect(out.phase).toBe("awaiting_payment");
      expect(out.resume_command).toBe(`npx pgai pgtrue status ${ORDER_UUID} --org acme --watch`);
      const orderCall = api.calls.find((c) => c.fn === "pgtrue_order_create")!;
      expect(orderCall.body.idempotency_key).toBe("11111111-2222-3333-4444-555555555555");
    } finally {
      api.stop();
    }
  });

  test("existing public_report.brief_uuid preflight short-circuits with exit 0 and shared brief URL", async () => {
    const api = startFakeApi({
      preflight: {
        eligible: false,
        reason: "public_report_exists",
        in_progress: false,
        public_report: {
          brief_uuid: BRIEF_UUID,
          grade: "A",
        },
      },
    });
    try {
      const r = await runCli(["pgtrue", ARTICLE_URL, "--org-id", "5225", "--json"], api.env);
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout);
      expect(out.existing_report).toBe(true);
      expect(out.brief_uuid).toBe(BRIEF_UUID);
      expect(out.grade).toBe("A");
      expect(out.report_url).toBe(`https://pgtrue.postgres.ai/shared/brief/${BRIEF_UUID}`);
      expect(api.calls.map((c) => c.fn)).toEqual(["pgtrue_preflight"]);

      const t = await runTty(["pgtrue", ARTICLE_URL, "--org-id", "5225"], api.env);
      expect(t.status).toBe(0);
      expect(t.screen).toContain(`https://pgtrue.postgres.ai/shared/brief/${BRIEF_UUID}`);
      expect(t.screen).toContain("Grade: A");
    } finally {
      api.stop();
    }
  });

  test("--coupon FRIENDS100 outputs price_cents: 0 and displays $0.00 USD (100% off)", async () => {
    const api = startFakeApi({
      promo: (body) => ({
        valid: body.promo_code === "FRIENDS100",
        code: "FRIENDS100",
        promotion_code_id: "promo_friends100",
        percent_off: 100,
        amount_cents: 6400,
        final_amount_cents: 0,
        discount_description: "100% off",
        error: null,
      }),
    });
    try {
      const r = await runCli(
        [
          "pgtrue",
          ARTICLE_URL,
          "--org-id",
          "5225",
          "--coupon",
          "FRIENDS100",
          "--yes",
          "--no-open",
          "--json",
        ],
        api.env,
      );
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout);
      expect(out.price_cents).toBe(0);
      expect(out.promo_code).toBe("FRIENDS100");
      expect(out.currency).toBe("USD");

      const promoCall = api.calls.find((c) => c.fn === "pgtrue_promo_validate")!;
      expect(promoCall.body).toEqual({ promo_code: "FRIENDS100", org_id: 5225 });

      const checkoutCall = api.calls.find((c) => c.fn === "pgtrue_checkout_create")!;
      expect(checkoutCall.body).toEqual({ order_id: ORDER_UUID, promo_code: "FRIENDS100" });

      const t = await runTty(
        ["pgtrue", ARTICLE_URL, "--org-id", "5225", "--coupon", "FRIENDS100", "--yes", "--no-open", "--no-wait"],
        api.env,
      );
      expect(t.status).toBe(0);
      expect(t.screen).toContain("$0.00 USD (100% off)");
    } finally {
      api.stop();
    }
  });

  test("--coupon INVALID fails fast before creating order or checkout", async () => {
    const api = startFakeApi({
      promo: {
        valid: false,
        code: "INVALID",
        promotion_code_id: null,
        percent_off: null,
        amount_cents: 6400,
        final_amount_cents: 6400,
        discount_description: null,
        error: "Promo code INVALID is expired or unknown.",
      },
    });
    try {
      const r = await runCli(
        ["pgtrue", ARTICLE_URL, "--org-id", "5225", "--coupon", "INVALID", "--yes", "--no-open", "--json"],
        api.env,
      );
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("Promo code INVALID is expired or unknown.");
      expect(api.calls.map((c) => c.fn)).toEqual(["pgtrue_preflight", "pgtrue_promo_validate"]);
    } finally {
      api.stop();
    }
  });

  test("non-TTY without --yes fails fast with clear consent error before order/checkout", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(["pgtrue", ARTICLE_URL, "--org-id", "5225", "--no-open"], api.env);
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("--yes");
      expect(r.stderr).toMatch(/public report/i);
      expect(api.calls.map((c) => c.fn)).toEqual(["pgtrue_preflight"]);
    } finally {
      api.stop();
    }
  });

  test("rejects non-https article URL before any API call", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(["pgtrue", "http://example.com/post", "--org-id", "5225", "--yes"], api.env);
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("https://");
      expect(api.calls).toHaveLength(0);
    } finally {
      api.stop();
    }
  });

  test("rejects unexpected non-Stripe checkout URL", async () => {
    const api = startFakeApi({
      checkoutCreate: { checkout_url: "https://evil.example/pay" },
    });
    try {
      const r = await runCli(
        ["pgtrue", ARTICLE_URL, "--org-id", "5225", "--yes", "--no-open", "--no-wait"],
        api.env,
      );
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("https://checkout.stripe.com/");
    } finally {
      api.stop();
    }
  });

  test("`true <url>` alias works identically to `pgtrue <url>`", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        ["true", ARTICLE_URL, "--org-id", "5225", "--yes", "--no-open", "--json"],
        api.env,
      );
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout);
      expect(out.order_id).toBe(ORDER_UUID);
      expect(out.checkout_url).toBe("https://checkout.stripe.com/c/pay/cs_test_123");
      expect(out.price_cents).toBe(6400);
      expect(out.currency).toBe("USD");
      expect(out.phase).toBe("awaiting_payment");
    } finally {
      api.stop();
    }
  });

  test("`pgtrue status <order-id>` displays canonical_url, open checkout.url, and polls with --watch", async () => {
    const api = startFakeApi({
      statusSequence: [
        {
          order_id: ORDER_UUID,
          phase: "awaiting_payment",
          billing_state: "pending_payment",
          fulfillment_state: "not_started",
          amount_cents: 6400,
          currency: "USD",
          canonical_url: ARTICLE_URL,
          created_at: "2026-12-17T05:00:00Z",
          delivery_deadline: "2026-12-18T05:00:00Z",
          checkout: {
            open: true,
            url: "https://checkout.stripe.com/c/pay/cs_resume_123",
          },
          run_status: null,
          report_url: null,
        },
        {
          order_id: ORDER_UUID,
          phase: "verifying",
          billing_state: "paid",
          fulfillment_state: "verifying",
          amount_cents: 6400,
          currency: "USD",
          canonical_url: ARTICLE_URL,
          created_at: "2026-12-17T05:00:00Z",
          delivery_deadline: "2026-12-18T05:00:00Z",
          checkout: { open: false, url: null },
          run_status: "running",
          report_url: null,
        },
        {
          order_id: ORDER_UUID,
          phase: "delivered",
          billing_state: "paid",
          fulfillment_state: "delivered",
          amount_cents: 6400,
          currency: "USD",
          canonical_url: ARTICLE_URL,
          created_at: "2026-12-17T05:00:00Z",
          delivery_deadline: "2026-12-18T05:00:00Z",
          checkout: { open: false, url: null },
          run_status: "completed",
          report_url: `https://pgtrue.postgres.ai/shared/brief/${BRIEF_UUID}`,
        },
      ],
    });
    try {
      // First call on TTY shows awaiting_payment with canonical_url and open checkout.url
      const tOpen = await runTty(["pgtrue", "status", ORDER_UUID, "--org-id", "5225"], api.env);
      expect(tOpen.status).toBe(0);
      expect(tOpen.screen).toContain(`Order ID: ${ORDER_UUID}`);
      expect(tOpen.screen).toContain("Phase:    awaiting_payment");
      expect(tOpen.screen).toContain(`URL:      ${ARTICLE_URL}`);
      expect(tOpen.screen).toContain("Amount:   $64.00 USD");
      expect(tOpen.screen).toContain("Checkout: https://checkout.stripe.com/c/pay/cs_resume_123");

      // --watch polls through verifying to delivered
      const rWatch = await runCli(["pgtrue", "status", ORDER_UUID, "--org-id", "5225", "--watch", "--json"], api.env);
      expect(rWatch.status).toBe(0);
      const watched = JSON.parse(rWatch.stdout);
      expect(watched.phase).toBe("delivered");
      expect(watched.canonical_url).toBe(ARTICLE_URL);
      expect(watched.report_url).toBe(`https://pgtrue.postgres.ai/shared/brief/${BRIEF_UUID}`);
    } finally {
      api.stop();
    }
  });

  test("`pgtrue status <invalid-id>` fails fast with exit code 2 before any API call", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(["pgtrue", "status", "not-a-uuid", "--org-id", "5225"], api.env);
      expect(r.status).toBe(2);
      expect(r.stderr).toContain("expected a UUID");
      expect(api.calls).toHaveLength(0);
    } finally {
      api.stop();
    }
  });

  test("`pgtrue status --watch` tolerates transient 5xx errors and recovers", async () => {
    const api = startFakeApi({
      statusSequence: [
        { status: 502, body: { message: "Bad Gateway" } },
        { status: 503, body: { message: "Service Unavailable" } },
        {
          order_id: ORDER_UUID,
          phase: "delivered",
          billing_state: "paid",
          fulfillment_state: "delivered",
          amount_cents: 6400,
          currency: "USD",
          canonical_url: ARTICLE_URL,
          created_at: "2026-12-17T05:00:00Z",
          delivery_deadline: "2026-12-18T05:00:00Z",
          checkout: { open: false, url: null },
          run_status: "completed",
          report_url: `https://pgtrue.postgres.ai/shared/brief/${BRIEF_UUID}`,
        },
      ],
    });
    try {
      const r = await runCli(["pgtrue", "status", ORDER_UUID, "--org-id", "5225", "--watch", "--json"], api.env);
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout);
      expect(out.phase).toBe("delivered");
      expect(api.calls.filter((c) => c.fn === "pgtrue_order_status")).toHaveLength(3);
    } finally {
      api.stop();
    }
  });

  test("`pgtrue list` unwraps { rows: [...] }, derives phases, and prints JSON and TTY table", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(["pgtrue", "list", "--org", "acme", "--limit", "5", "--json"], api.env);
      expect(r.status).toBe(0);
      const rows = JSON.parse(r.stdout);
      expect(Array.isArray(rows)).toBe(true);
      expect(rows).toHaveLength(2);
      expect(rows[0].id).toBe(ORDER_UUID);
      expect(rows[0].phase).toBe("delivered");
      expect(rows[0].canonical_url).toBe(ARTICLE_URL);
      expect(rows[1].id).toBe(ORDER_UUID_2);
      expect(rows[1].phase).toBe("awaiting_payment");

      const listCall = api.calls.find((c) => c.fn === "pgtrue_orders_list")!;
      expect(listCall.body).toEqual({ org_id: 5225, limit: 5 });
      expect(listCall.headers["x-pgai-org"]).toBe("acme");

      const t = await runTty(["pgtrue", "list", "--org-id", "5225"], api.env);
      expect(t.status).toBe(0);
      expect(t.screen).toContain("ORDER ID");
      expect(t.screen).toContain("AMOUNT");
      expect(t.screen).toContain(ORDER_UUID);
      expect(t.screen).toContain("delivered");
      expect(t.screen).toContain("awaiting_payment");
      expect(t.screen).toContain("$64.00 USD");
      expect(t.screen).toContain(ARTICLE_URL);
    } finally {
      api.stop();
    }
  });

  test("`pgtrue list --limit 101` is rejected (max 100)", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(["pgtrue", "list", "--org-id", "5225", "--limit", "101"], api.env);
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("1 and 100");
      expect(api.calls).toHaveLength(0);
    } finally {
      api.stop();
    }
  });

  test("global token without --org fails fast before any API call", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(["pgtrue", ARTICLE_URL, "--yes", "--no-open"], {
        ...api.env,
        PGAI_API_KEY: "pai_global_test",
      });
      expect(r.status).toBe(1);
      expect(r.stderr).toContain("--org <alias>");
      expect(api.calls).toHaveLength(0);
    } finally {
      api.stop();
    }
  });

  test("orderPhase matches SQL v1.pgtrue_order_status_20261216 contract", () => {
    expect(orderPhase({ billing_state: "paid", fulfillment_state: "not_admitted" })).toBe("confirming_payment");
    expect(orderPhase({ billing_state: "credit_redeemed", fulfillment_state: "failed" })).toBe("cancelled");
    expect(orderPhase({ billing_state: "credit_redeemed", fulfillment_state: "not_admitted" })).toBe("confirming_payment");
    expect(orderPhase({ billing_state: "credit_redeemed", fulfillment_state: "queued" })).toBe("queued");
    expect(orderPhase({ billing_state: "paid", fulfillment_state: "running" })).toBe("running");
    expect(orderPhase({ billing_state: "paid", fulfillment_state: "delivered" })).toBe("delivered");
    expect(orderPhase({ billing_state: "expired", fulfillment_state: "queued" })).toBe("cancelled");
    expect(orderPhase({ billing_state: "refund_pending", fulfillment_state: "delivered" })).toBe("refund_pending");
    expect(orderPhase({ billing_state: "refunded", fulfillment_state: "failed" })).toBe("refunded");
    expect(orderPhase({ billing_state: "cancelled", fulfillment_state: "queued" })).toBe("cancelled");
    expect(orderPhase({ billing_state: "pending_payment", fulfillment_state: "not_admitted" })).toBe("awaiting_payment");
  });

  test("credit_redeemed displays $0.00 in both `pgtrue list` and `pgtrue status`, and derives SQL-aligned phases", async () => {
    const ORDER_UUID_3 = "33333333-4444-4555-8666-777777777777";
    const api = startFakeApi({
      ordersList: {
        rows: [
          {
            id: ORDER_UUID,
            canonical_url: ARTICLE_URL,
            billing_state: "paid",
            fulfillment_state: "not_admitted",
            amount_cents: 6400,
            currency: "USD",
            created_at: "2026-12-17T05:00:00Z",
            delivery_deadline: "2026-12-18T05:00:00Z",
          },
          {
            id: ORDER_UUID_2,
            canonical_url: "https://postgres.example/post-2",
            billing_state: "credit_redeemed",
            fulfillment_state: "failed",
            amount_cents: 6400,
            currency: "USD",
            created_at: "2026-12-17T06:00:00Z",
            delivery_deadline: null,
          },
          {
            id: ORDER_UUID_3,
            canonical_url: "https://postgres.example/post-3",
            billing_state: "credit_redeemed",
            fulfillment_state: "queued",
            amount_cents: 6400,
            currency: "USD",
            created_at: "2026-12-17T07:00:00Z",
            delivery_deadline: "2026-12-18T07:00:00Z",
          },
        ],
      },
      statusSequence: [
        {
          order_id: ORDER_UUID_2,
          billing_state: "credit_redeemed",
          fulfillment_state: "failed",
          amount_cents: 6400,
          currency: "USD",
          canonical_url: "https://postgres.example/post-2",
          created_at: "2026-12-17T06:00:00Z",
          delivery_deadline: null,
          checkout: { open: false, url: null },
          run_status: "failed",
          report_url: null,
        },
        {
          order_id: ORDER_UUID_3,
          billing_state: "credit_redeemed",
          fulfillment_state: "queued",
          amount_cents: 6400,
          currency: "USD",
          canonical_url: "https://postgres.example/post-3",
          created_at: "2026-12-17T07:00:00Z",
          delivery_deadline: "2026-12-18T07:00:00Z",
          checkout: { open: false, url: null },
          run_status: "queued",
          report_url: null,
        },
      ],
    });
    try {
      // `pgtrue list --json` derives phases matching SQL
      const rList = await runCli(["pgtrue", "list", "--org-id", "5225", "--json"], api.env);
      expect(rList.status).toBe(0);
      const rows = JSON.parse(rList.stdout);
      expect(rows).toHaveLength(3);
      expect(rows[0].phase).toBe("confirming_payment");
      expect(rows[1].phase).toBe("cancelled");
      expect(rows[2].phase).toBe("queued");

      // `pgtrue list` TTY displays $64.00 for paid and $0.00 for credit_redeemed
      const tList = await runTty(["pgtrue", "list", "--org-id", "5225"], api.env);
      expect(tList.status).toBe(0);
      const lines = tList.screen.split("\n");
      const paidLine = lines.find((l) => l.includes(ORDER_UUID)) ?? "";
      const failedRedeemedLine = lines.find((l) => l.includes(ORDER_UUID_2)) ?? "";
      const queuedRedeemedLine = lines.find((l) => l.includes(ORDER_UUID_3)) ?? "";
      expect(paidLine).toContain("confirming_payment");
      expect(paidLine).toContain("$64.00 USD");
      expect(failedRedeemedLine).toContain("cancelled");
      expect(failedRedeemedLine).toContain("$0.00 USD");
      expect(failedRedeemedLine).not.toContain("$64.00");
      expect(queuedRedeemedLine).toContain("queued");
      expect(queuedRedeemedLine).toContain("$0.00 USD");
      expect(queuedRedeemedLine).not.toContain("$64.00");

      // `pgtrue status` TTY displays cancelled + $0.00 for (credit_redeemed, failed)
      const tFailedStatus = await runTty(["pgtrue", "status", ORDER_UUID_2, "--org-id", "5225"], api.env);
      expect(tFailedStatus.status).toBe(0);
      expect(tFailedStatus.screen).toContain("Phase:    cancelled");
      expect(tFailedStatus.screen).toContain("Amount:   $0.00 USD");
      expect(tFailedStatus.screen).not.toContain("$64.00");

      // `pgtrue status` TTY displays queued + $0.00 for (credit_redeemed, queued, amount_cents: 6400)
      const tQueuedStatus = await runTty(["pgtrue", "status", ORDER_UUID_3, "--org-id", "5225"], api.env);
      expect(tQueuedStatus.status).toBe(0);
      expect(tQueuedStatus.screen).toContain("Phase:    queued");
      expect(tQueuedStatus.screen).toContain("Amount:   $0.00 USD");
      expect(tQueuedStatus.screen).not.toContain("$64.00");

      // Direct formatter checks as well
      const humanFailed = formatStatusHuman({
        order_id: ORDER_UUID_2,
        billing_state: "credit_redeemed",
        fulfillment_state: "failed",
        amount_cents: 6400,
        currency: "USD",
      });
      expect(humanFailed).toContain("Phase:    cancelled");
      expect(humanFailed).toContain("Amount:   $0.00 USD");

      const tableQueued = formatOrdersTable([
        {
          id: ORDER_UUID_3,
          canonical_url: "https://postgres.example/post-3",
          billing_state: "credit_redeemed",
          fulfillment_state: "queued",
          amount_cents: 6400,
          currency: "USD",
          created_at: "2026-12-17T07:00:00Z",
        },
      ]);
      expect(tableQueued).toContain("queued");
      expect(tableQueued).toContain("$0.00 USD");
      expect(tableQueued).not.toContain("$64.00");
    } finally {
      api.stop();
    }
  });
});
