/** Init must never open a browser for scripts or JSON consumers. */
export async function ensureInitAuth(
  interactive: boolean,
  deps: { signedIn: () => boolean; login: () => Promise<void> },
): Promise<"ready" | "non-interactive" | "signed-out"> {
  if (!interactive) return "non-interactive";
  if (!deps.signedIn()) await deps.login();
  return deps.signedIn() ? "ready" : "signed-out";
}
