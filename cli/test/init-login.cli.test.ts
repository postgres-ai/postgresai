import {expect, test} from "bun:test";
import {mkdtempSync, mkdirSync, writeFileSync, rmSync} from "fs";
import {tmpdir} from "os";
import {join, resolve} from "path";

async function initFlow({tty = true, json = false, rejectLogin = false, globalToken = false, orgId = undefined as string | undefined} = {}) {
  const dir = mkdtempSync(join(tmpdir(), "pgai-init-login-"));
  const fakebin = join(dir, "bin"); mkdirSync(fakebin);
  for (const name of ["open", "xdg-open"]) writeFileSync(join(fakebin, name), "#!/bin/sh\nexit 0\n", {mode: 0o755});
  const calls: string[] = [];
  const api = Bun.serve({hostname: "127.0.0.1", port: 0, async fetch(req) {
    const path = new URL(req.url).pathname; calls.push(path);
    if (path.endsWith("oauth_init")) {
      const body = await req.json() as {redirect_uri: string; state: string};
      setTimeout(() => { void fetch(`${body.redirect_uri}?code=fake-code&state=${encodeURIComponent(body.state)}`).catch(() => {}); }, 100);
      return Response.json({});
    }
    if (path.endsWith("oauth_token_exchange")) return rejectLogin
      ? Response.json({error: "test rejected login"}, {status: 400})
      : Response.json({api_token: globalToken ? "pai_global_test_init" : "test-init-key", org_id: 7});
    return new Response("unexpected RPC", {status: 500});
  }});
  let screen = "";
  let prompted = false;
  const env = {...process.env, HOME: dir, XDG_CONFIG_HOME: join(dir, ".config"), PGAI_API_KEY: "", PGAI_ORG: "", PGAI_ORG_ID: "", PATH: fakebin, CI: "", PGAI_NO_FEEDBACK_TIP: "1"};
  const args = [process.execPath, resolve(import.meta.dir, "../bin/postgres-ai.ts"), "--api-base-url", `http://127.0.0.1:${api.port}/api/general`, "init", ...(orgId ? ["--org-id", orgId] : []), ...(json ? ["--json"] : [])];
  const proc = tty ? Bun.spawn(args, {env, terminal: {cols: 120, rows: 40, data(t, data) {
    screen += new TextDecoder().decode(data);
    if (!prompted && screen.includes("Database URL (postgresql://")) { prompted = true; t.write("\x03"); }
  }}}) : Bun.spawn(args, {env, stdin: "ignore", stdout: "pipe", stderr: "pipe"});
  const timer = setTimeout(() => proc.kill(), 15000);
  try {
    const output = tty ? Promise.resolve("") : Promise.all([new Response(proc.stdout as ReadableStream).text(), new Response(proc.stderr as ReadableStream).text()]).then(x => x.join("\n"));
    const code = await proc.exited;
    screen += await output;
    return {code, screen, prompted, calls};
  } finally { clearTimeout(timer); proc.terminal?.close(); api.stop(true); rmSync(dir, {recursive: true, force: true}); }
}

test("TTY init completes inline OAuth on the root API URL and continues to the database prompt", async () => {
  const r = await initFlow();
  expect(r.screen).toContain("Authentication successful"); expect(r.prompted).toBe(true);
  expect(r.calls).toEqual(["/api/general/rpc/oauth_init", "/api/general/rpc/oauth_token_exchange"]);
  expect(r.code).toBe(130);
});
test("TTY --json never opens login and keeps fail-fast output", async () => {
  const r = await initFlow({json: true}); expect(r.calls).toEqual([]);expect(r.prompted).toBe(false);expect(r.code).toBe(3);expect(r.screen).toContain('"action_required"');
});
test("piped init never opens login", async () => {
  const r = await initFlow({tty: false});expect(r.calls).toEqual([]);expect(r.code).toBe(3);expect(r.screen).toContain("agents and scripts");
});
test("failed inline OAuth never proceeds to the database prompt", async () => {
  const r = await initFlow({rejectLogin: true});expect(r.prompted).toBe(false);expect(r.code).toBe(1);expect(r.screen).toContain("Failed to exchange code");
});

test("inline global login without org selection stops cleanly before database prompt", async () => {
  const r = await initFlow({globalToken: true});
  expect(r.code).toBe(3); expect(r.prompted).toBe(false);
  expect(r.screen).toContain("This command needs an organization");
  expect(r.screen).not.toContain("OrgScopeError:");
  expect(r.screen).not.toContain("at requireOrgScope");
});
test("inline global login with explicit org continues to database prompt", async () => {
  const r = await initFlow({globalToken: true, orgId: "5"});
  expect(r.screen).toContain("Authentication successful"); expect(r.prompted).toBe(true); expect(r.code).toBe(130);
});
