/**
 * Shared machine tenant manager (#1378): the host channel client.
 * Every call carries the host credential in the access-token header; the platform takes
 * the host from it. A failed call throws; the caller keeps the previous state.
 */
import type { DesiredSet } from "./plan";

export interface TenantSecrets {
  db_urls: string[];
  rds_role_arn: string | null;
  rds_external_id: string | null;
  box_token: string | null;
  box_token_version: number;
  project: string;
  cluster: string | null;
  /** Supabase Database Token Access (#1421): the tenant logs in with a token its own relay fetches. */
  supabase_db_token?: boolean;
  /** The tenant's instance secret, which its relay sends to fetch the token. */
  instance_secret?: string | null;
  /** Host metrics through the token relay (platform-all#1455): on, and the Supabase project ref. */
  supabase_host_metrics?: boolean;
  supabase_project_ref?: string | null;
}

export class HostChannel {
  constructor(
    private apiBaseUrl: string,
    private credential: () => string,
    private extraHeaders: Record<string, string> = {},
    private fetchImpl: typeof fetch = fetch,
  ) {}

  private async rpc<T>(name: string, body: Record<string, unknown>): Promise<T> {
    const url = `${this.apiBaseUrl.replace(/\/+$/, "")}/rpc/${name}`;
    const r = await this.fetchImpl(url, {
      method: "POST",
      headers: { "content-type": "application/json", "access-token": this.credential(), ...this.extraHeaders },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(30_000),
    });
    const text = await r.text();
    if (!r.ok) {
      let detail = text.slice(0, 300);
      try {
        const e = JSON.parse(text) as { message?: string; details?: string };
        detail = [e.message, e.details].filter(Boolean).join(": ");
      } catch {
        // keep the raw text
      }
      throw new Error(`${name}: HTTP ${r.status}: ${detail}`);
    }
    return JSON.parse(text) as T;
  }

  sync(knownGeneration: number | null): Promise<(DesiredSet & { unchanged: false; next_poll_ms: number }) | { unchanged: true; set_generation: number; next_poll_ms: number }> {
    return this.rpc("shared_host_sync", { p_known_generation: knownGeneration });
  }

  secrets(tenantId: string): Promise<TenantSecrets> {
    return this.rpc("shared_host_tenant_secrets", { p_tenant_id: tenantId });
  }

  report(report: Record<string, unknown>): Promise<{ ok: boolean }> {
    return this.rpc("shared_host_report", { p_report: report });
  }

  confirmCredential(version: number): Promise<{ ok: boolean }> {
    return this.rpc("shared_host_credential_confirm", { p_version: version });
  }

  /** The host's frozen tenants with Console jobs waiting (nothing is claimed: their own runners do). */
  frozenJobPoll(): Promise<{ tenants: string[]; next_poll_ms: number }> {
    return this.rpc("shared_host_frozen_job_poll", {});
  }
}
