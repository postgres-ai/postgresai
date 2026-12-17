import { describe, test, expect } from "bun:test";
import { resolve } from "path";
import { mkdtempSync } from "fs";
import { tmpdir } from "os";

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

interface FakePgtrueOpts {
  orgs?: Array<{ org_id: number; alias: string; name: string; is_active: boolean }>;
  preflight?: Body;
  promo?: Body | ((body: Body) => Body);
  orderCreate?: Body;
  checkoutCreate?: Body;
  statusSequence?: Body[];
  ordersList?: Body[];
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
          return json({ eligible: true, price_cents: 6400, ...opts.preflight });
        case "pgtrue_promo_validate": {
          const reply =
            typeof opts.promo === "function"
              ? opts.promo(body)
              : (opts.promo ?? { valid: true, discount_percent: 100, final_price_cents: 0 });
          return json(reply);
        }
        case "pgtrue_order_create":
          return json({ order_id: "ord_123", phase: "pending_payment", ...opts.orderCreate });
        case "pgtrue_checkout_create":
          return json({
            order_id: body.order_id ?? "ord_123",
            checkout_url: "https://checkout.stripe.com/c/pay/cs_test_123",
            ...opts.checkoutCreate,
          });
        case "pgtrue_order_status": {
          const seq = opts.statusSequence ?? [
            { order_id: body.order_id ?? "ord_123", phase: "verifying" },
            {
              order_id: body.order_id ?? "ord_123",
              phase: "delivered",
              url: "https://postgres.example/post",
              report_url: "https://pgtrue.postgres.ai/reports/ord_123",
            },
          ];
          const item = seq[Math.min(statusCallIndex, seq.length - 1)];
          statusCallIndex++;
          return json(item);
        }
        case "pgtrue_orders_list":
          return json(
            opts.ordersList ?? [
              {
                order_id: "ord_123",
                phase: "delivered",
                url: "https://postgres.example/post",
                report_url: "https://pgtrue.postgres.ai/reports/ord_123",
                created_at: "2026-12-17T05:00:00Z",
              },
            ],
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

const ARTICLE_URL = "https://postgres.example/post";

describe("pgai pgtrue", () => {
  test("submit $64 happy path with --yes --no-open --json polls to delivered", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        ["pgtrue", ARTICLE_URL, "--org-id", "5225", "--yes", "--no-open", "--json"],
        api.env,
      );
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout);
      expect(out).toEqual({
        order_id: "ord_123",
        url: ARTICLE_URL,
        checkout_url: "https://checkout.stripe.com/c/pay/cs_test_123",
        phase: "delivered",
        report_url: "https://pgtrue.postgres.ai/reports/ord_123",
        price_cents: 6400,
      });

      expect(api.calls.map((c) => c.fn)).toEqual([
        "pgtrue_preflight",
        "pgtrue_order_create",
        "pgtrue_checkout_create",
        "pgtrue_order_status",
        "pgtrue_order_status",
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
      expect(checkoutCall.body).toEqual({ order_id: "ord_123" });
    } finally {
      api.stop();
    }
  });

  test("submit with --no-wait returns immediately without polling", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(
        [
          "pgtrue",
          ARTICLE_URL,
          "--org-id",
          "5225",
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
      expect(out.order_id).toBe("ord_123");
      expect(out.checkout_url).toBe("https://checkout.stripe.com/c/pay/cs_test_123");
      expect(api.calls.map((c) => c.fn)).toEqual([
        "pgtrue_preflight",
        "pgtrue_order_create",
        "pgtrue_checkout_create",
      ]);
      const orderCall = api.calls.find((c) => c.fn === "pgtrue_order_create")!;
      expect(orderCall.body.idempotency_key).toBe("11111111-2222-3333-4444-555555555555");
    } finally {
      api.stop();
    }
  });

  test("existing public report preflight short-circuits with exit 0 and no order/checkout", async () => {
    const api = startFakeApi({
      preflight: {
        eligible: false,
        existing_report_url: "https://pgtrue.postgres.ai/reports/existing-1",
      },
    });
    try {
      const r = await runCli(["pgtrue", ARTICLE_URL, "--org-id", "5225", "--json"], api.env);
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout);
      expect(out.existing_report).toBe(true);
      expect(out.report_url).toBe("https://pgtrue.postgres.ai/reports/existing-1");
      expect(api.calls.map((c) => c.fn)).toEqual(["pgtrue_preflight"]);
    } finally {
      api.stop();
    }
  });

  test("--coupon FRIENDS100 valid 100% discount ($0.00) passes promo_code to checkout", async () => {
    const api = startFakeApi({
      promo: (body) => ({
        valid: body.promo_code === "FRIENDS100",
        promo_code: "FRIENDS100",
        discount_percent: 100,
        final_price_cents: 0,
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
          "--no-wait",
          "--json",
        ],
        api.env,
      );
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout);
      expect(out.price_cents).toBe(0);
      expect(out.promo_code).toBe("FRIENDS100");

      const promoCall = api.calls.find((c) => c.fn === "pgtrue_promo_validate")!;
      expect(promoCall.body).toEqual({ promo_code: "FRIENDS100", org_id: 5225 });

      const checkoutCall = api.calls.find((c) => c.fn === "pgtrue_checkout_create")!;
      expect(checkoutCall.body).toEqual({ order_id: "ord_123", promo_code: "FRIENDS100" });

      // Also check TTY output shows "$0.00 (100% off)"
      const t = await runTty(
        ["pgtrue", ARTICLE_URL, "--org-id", "5225", "--coupon", "FRIENDS100", "--yes", "--no-open", "--no-wait"],
        api.env,
      );
      expect(t.status).toBe(0);
      expect(t.screen).toContain("$0.00 (100% off)");
    } finally {
      api.stop();
    }
  });

  test("--coupon INVALID fails fast before creating order or checkout", async () => {
    const api = startFakeApi({
      promo: { valid: false, error: "Promo code INVALID is expired or unknown." },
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
        ["true", ARTICLE_URL, "--org-id", "5225", "--yes", "--no-open", "--no-wait", "--json"],
        api.env,
      );
      expect(r.status).toBe(0);
      const out = JSON.parse(r.stdout);
      expect(out.order_id).toBe("ord_123");
      expect(out.checkout_url).toBe("https://checkout.stripe.com/c/pay/cs_test_123");
      expect(out.price_cents).toBe(6400);
    } finally {
      api.stop();
    }
  });

  test("`pgtrue status <order-id>` works for both --json, --watch, and TTY", async () => {
    const api = startFakeApi({
      statusSequence: [
        { order_id: "ord_123", phase: "verifying", url: ARTICLE_URL },
        {
          order_id: "ord_123",
          phase: "delivered",
          url: ARTICLE_URL,
          report_url: "https://pgtrue.postgres.ai/reports/ord_123",
        },
      ],
    });
    try {
      const r1 = await runCli(["pgtrue", "status", "ord_123", "--org-id", "5225", "--json"], api.env);
      expect(r1.status).toBe(0);
      expect(JSON.parse(r1.stdout).phase).toBe("verifying");

      const r2 = await runCli(["pgtrue", "status", "ord_123", "--org-id", "5225", "--watch", "--json"], api.env);
      expect(r2.status).toBe(0);
      const watched = JSON.parse(r2.stdout);
      expect(watched.phase).toBe("delivered");
      expect(watched.report_url).toBe("https://pgtrue.postgres.ai/reports/ord_123");

      const t = await runTty(["pgtrue", "status", "ord_123", "--org-id", "5225"], api.env);
      expect(t.status).toBe(0);
      expect(t.screen).toContain("Order ID: ord_123");
      expect(t.screen).toContain("Phase:    delivered");
      expect(t.screen).toContain("Report:   https://pgtrue.postgres.ai/reports/ord_123");
    } finally {
      api.stop();
    }
  });

  test("`pgtrue list` resolves --org alias via orgs_list and prints JSON and TTY table", async () => {
    const api = startFakeApi();
    try {
      const r = await runCli(["pgtrue", "list", "--org", "acme", "--limit", "5", "--json"], api.env);
      expect(r.status).toBe(0);
      const rows = JSON.parse(r.stdout);
      expect(Array.isArray(rows)).toBe(true);
      expect(rows[0].order_id).toBe("ord_123");

      const listCall = api.calls.find((c) => c.fn === "pgtrue_orders_list")!;
      expect(listCall.body).toEqual({ org_id: 5225, limit: 5 });
      expect(listCall.headers["x-pgai-org"]).toBe("acme");

      const t = await runTty(["pgtrue", "list", "--org-id", "5225"], api.env);
      expect(t.status).toBe(0);
      expect(t.screen).toContain("ORDER ID");
      expect(t.screen).toContain("ord_123");
      expect(t.screen).toContain("delivered");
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
});
