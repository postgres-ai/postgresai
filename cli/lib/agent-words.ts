/**
 * The next step in a result, in the words of who reads it (postgresai#597): a person gets the
 * `pgai` command, an agent on the MCP server gets the tool call that does the same. One place, so
 * an agent's `next` never names a command it cannot run.
 */

/** A word for the user's shell: quoted unless plain (a name made in the console is free text). */
export const shellWord = (s: string): string => (/^[\w./:@%+=,-]+$/.test(s) ? s : `'${s.replace(/'/g, "'\\''")}'`);

const quoted = (s: string | number): string => JSON.stringify(String(s));

export interface Words {
  /** Follow one instance until it is ready. */
  watch(id: string): string;
  /** The org's monitoring instances. */
  list: string;
  /** Stop monitoring one instance (by id or name): for a person, confirmed; for an agent, once the user confirms. */
  remove(ref: string): string;
  /** Set an instance's vCPUs (`n` may be a placeholder such as <n>). */
  setVcpus(ref: string, n: string | number): string;
  /** The deploy itself, as a noun ("run <deploy> again"). */
  deploy: string;
  /** Run the deploy again (lower case, for the middle of a sentence). */
  rerun: string;
  /** An option: `--cli-name` for a person, `tool_arg` for an agent. */
  flag(cli: string, arg?: string): string;
}

const CLI: Words = {
  watch: (id) => `pgai mon instances watch ${id}`,
  list: "pgai mon instances list",
  remove: (ref) => `pgai mon instances delete ${shellWord(ref)} --yes`,
  setVcpus: (ref, n) => `pgai mon instances set ${shellWord(ref)} --vcpus ${n}`,
  deploy: "pgai mon deploy",
  rerun: "re-run pgai mon deploy",
  flag: (cli) => `--${cli}`,
};

const AGENT: Words = {
  watch: (id) => `monitoring_instance_status with id_or_name ${quoted(id)}`,
  list: "list_monitoring_instances",
  // Never with yes: true: the tool asks for the user's confirmation first (postgresai#597 design review).
  remove: (ref) => `delete_monitoring_instance with id_or_name ${quoted(ref)} (it stops monitoring: ask the user first)`,
  setVcpus: (ref, n) => `set_monitoring_instance with id_or_name ${quoted(ref)} and vcpus: ${n}`,
  deploy: "deploy_monitoring",
  rerun: "call deploy_monitoring again",
  flag: (cli, arg) => arg ?? cli.replace(/-/g, "_"),
};

/** The words for a person (`agent` false) or for an agent on the MCP server. */
export const words = (agent?: boolean): Words => (agent ? AGENT : CLI);
