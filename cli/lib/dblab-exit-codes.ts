/**
 * The non-interactive CLI contract for the DBLab 5 surface (A2,
 * database-lab#823): exit codes, the JSON result envelope, and the one rule
 * deciding whether a command may talk to a human.
 *
 *   0  ok
 *   1  failure (transport, engine error, bug) — the generic catch-all
 *   2  validation or compatibility: bad input, an unsupported version/provider;
 *      nothing was changed
 *   3  a human must act (approve billing, add a credential, sign in): the
 *      envelope's `action_required_url` says where; nothing was launched
 *   4  a policy check failed (e.g. `pgai dblab verify` lock budget): the
 *      command ran, the result is a "no"
 *
 * A non-interactive run (no TTY on stdin or stdout, `--non-interactive`, or
 * `CI=true`) NEVER prompts, NEVER opens a browser, and NEVER launches or bills
 * anything when it refuses: it emits the envelope with code 3 and stops.
 */

export const EXIT_OK = 0;
export const EXIT_FAILURE = 1;
export const EXIT_VALIDATION_OR_COMPAT = 2;
export const EXIT_HUMAN_ACTION_REQUIRED = 3;
export const EXIT_POLICY_FAILED = 4;

export type ExitCode =
  | typeof EXIT_OK
  | typeof EXIT_FAILURE
  | typeof EXIT_VALIDATION_OR_COMPAT
  | typeof EXIT_HUMAN_ACTION_REQUIRED
  | typeof EXIT_POLICY_FAILED;

export const EXIT_CODES: readonly ExitCode[] = [
  EXIT_OK,
  EXIT_FAILURE,
  EXIT_VALIDATION_OR_COMPAT,
  EXIT_HUMAN_ACTION_REQUIRED,
  EXIT_POLICY_FAILED,
];

export interface NonInteractiveOpts {
  nonInteractive?: boolean;
}

/** What `isNonInteractive` looks at; injectable so tests do not depend on the runner's TTY. */
export interface InteractivityProbe {
  stdoutIsTTY?: boolean;
  stdinIsTTY?: boolean;
  env?: Record<string, string | undefined>;
}

/**
 * True when nobody can answer a prompt: stdout or stdin is not a terminal,
 * `--non-interactive` was passed, or `CI=true`.
 */
export function isNonInteractive(opts: NonInteractiveOpts = {}, probe: InteractivityProbe = {}): boolean {
  const stdoutIsTTY = probe.stdoutIsTTY ?? !!process.stdout.isTTY;
  const stdinIsTTY = probe.stdinIsTTY ?? !!process.stdin.isTTY;
  const env = probe.env ?? process.env;
  return !stdoutIsTTY || !stdinIsTTY || !!opts.nonInteractive || env.CI === "true";
}

export interface ResultError {
  message: string;
  /** Machine-readable reason, e.g. `billing_approval_required`, `invalid_argument`. */
  reason?: string;
}

/** The one JSON object a v5 command prints on stdout with --json (or non-interactive). */
export interface ResultEnvelope<T = unknown> {
  ok: boolean;
  code: ExitCode;
  action_required_url?: string;
  data?: T;
  error?: ResultError;
  warnings?: string[];
}

/** Error carrying its exit code (and, for code 3, where the human acts). */
export class CliContractError extends Error {
  readonly code: ExitCode;
  readonly reason?: string;
  readonly actionRequiredUrl?: string;
  constructor(code: ExitCode, message: string, opts: { reason?: string; actionRequiredUrl?: string } = {}) {
    super(message);
    this.name = "CliContractError";
    this.code = code;
    this.reason = opts.reason;
    this.actionRequiredUrl = opts.actionRequiredUrl;
  }
}

export function validationError(message: string, reason = "invalid_argument"): CliContractError {
  return new CliContractError(EXIT_VALIDATION_OR_COMPAT, message, { reason });
}

export function actionRequired(message: string, url: string, reason = "action_required"): CliContractError {
  return new CliContractError(EXIT_HUMAN_ACTION_REQUIRED, message, { reason, actionRequiredUrl: url });
}

/**
 * Build a well-formed envelope. `ok` is derived from `code` (only 0 is ok) so
 * the two can never disagree; code 3 must carry an `action_required_url`.
 */
export function makeEnvelope<T>(input: {
  code: ExitCode;
  data?: T;
  error?: ResultError | string;
  action_required_url?: string;
  warnings?: string[];
}): ResultEnvelope<T> {
  if (!EXIT_CODES.includes(input.code)) {
    throw new Error(`unknown exit code ${String(input.code)}`);
  }
  if (input.code === EXIT_HUMAN_ACTION_REQUIRED && !input.action_required_url) {
    throw new Error("an action-required result (code 3) must carry action_required_url");
  }
  const env: ResultEnvelope<T> = { ok: input.code === EXIT_OK, code: input.code };
  if (input.action_required_url) env.action_required_url = input.action_required_url;
  if (input.data !== undefined) env.data = input.data;
  if (input.error !== undefined) {
    env.error = typeof input.error === "string" ? { message: input.error } : input.error;
  }
  if (input.warnings && input.warnings.length > 0) env.warnings = input.warnings;
  return env;
}

/** Map any thrown value to an envelope: a CliContractError keeps its code, anything else is 1. */
export function envelopeFromError(err: unknown, warnings?: string[]): ResultEnvelope<never> {
  if (err instanceof CliContractError) {
    return makeEnvelope({
      code: err.code,
      error: { message: err.message, ...(err.reason ? { reason: err.reason } : {}) },
      action_required_url: err.actionRequiredUrl,
      warnings,
    });
  }
  const message = err instanceof Error ? err.message : String(err);
  return makeEnvelope({ code: EXIT_FAILURE, error: { message }, warnings });
}

export interface EmitOptions extends NonInteractiveOpts {
  json?: boolean;
  /** Human rendering of `data` for TTY output; default is pretty JSON. */
  render?: (data: unknown) => string;
  /** Injectable writers (tests). */
  stdout?: (s: string) => void;
  stderr?: (s: string) => void;
  probe?: InteractivityProbe;
  /** Do not touch process.exitCode (tests). */
  noExitCode?: boolean;
}

/**
 * Print a result and set the exit code; returns the code.
 *
 * JSON mode (`--json` or non-interactive): exactly one envelope on stdout,
 * nothing else there. Human mode: data on stdout, the error / action /
 * warnings on stderr.
 */
export function emitResult<T>(envelope: ResultEnvelope<T>, opts: EmitOptions = {}): ExitCode {
  const out = opts.stdout ?? ((s: string) => process.stdout.write(s));
  const err = opts.stderr ?? ((s: string) => process.stderr.write(s));
  const json = !!opts.json || isNonInteractive(opts, opts.probe);
  if (json) {
    out(JSON.stringify(envelope, null, 2) + "\n");
  } else {
    if (envelope.data !== undefined) {
      let text: string;
      try {
        text = opts.render ? opts.render(envelope.data) : JSON.stringify(envelope.data, null, 2);
      } catch {
        // A renderer must never change the exit code or hide the error: fall back to JSON.
        text = JSON.stringify(envelope.data, null, 2);
      }
      if (text) out(text.endsWith("\n") ? text : text + "\n");
    }
    for (const w of envelope.warnings ?? []) err(`warning: ${w}\n`);
    if (envelope.error) err(`${envelope.error.message}\n`);
    if (envelope.action_required_url) err(`Action required: ${envelope.action_required_url}\n`);
  }
  if (!opts.noExitCode) process.exitCode = envelope.code;
  return envelope.code;
}

/**
 * Guard for anything that needs a human (a prompt, a browser, a billing
 * approval). Non-interactive: throws code 3 with the URL, before any side
 * effect. Interactive: returns, and the caller may ask.
 */
export function requireInteractiveOrRefuse(
  what: string,
  actionUrl: string,
  opts: NonInteractiveOpts & { probe?: InteractivityProbe; reason?: string } = {}
): void {
  if (isNonInteractive(opts, opts.probe)) {
    throw actionRequired(`${what} needs a human; refusing in non-interactive mode. Finish here: ${actionUrl}`, actionUrl, opts.reason);
  }
}
