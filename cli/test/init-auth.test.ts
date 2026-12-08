import {expect, test, mock} from "bun:test";
import {ensureInitAuth} from "../lib/init-auth";

test("interactive signed-out init logs in inline and re-reads credentials", async () => {
  let signedIn = false;
  const login = mock(async () => { signedIn = true; });
  expect(await ensureInitAuth(true, { signedIn: () => signedIn, login })).toBe("ready");
  expect(login).toHaveBeenCalledTimes(1);
});
test("already authenticated init does not log in again", async () => {
  const login = mock(async () => {});
  expect(await ensureInitAuth(true, { signedIn: () => true, login })).toBe("ready");
  expect(login).not.toHaveBeenCalled();
});
test("non-interactive / JSON init fails fast without login or credential access", async () => {
  const login = mock(async () => {}); const signedIn = mock(() => false);
  expect(await ensureInitAuth(false, {signedIn, login})).toBe("non-interactive");
  expect(login).not.toHaveBeenCalled();expect(signedIn).not.toHaveBeenCalled();
});
test("unsuccessful login never permits init to continue", async () => {
  expect(await ensureInitAuth(true, {signedIn: () => false, login: async () => {}})).toBe("signed-out");
  await expect(ensureInitAuth(true, {signedIn: () => false, login: async () => {throw new Error("cancelled")}})).rejects.toThrow("cancelled");
});
