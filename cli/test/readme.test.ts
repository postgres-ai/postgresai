import { expect, test } from "bun:test";
import { readFileSync } from "fs";
import { resolve } from "path";

test("npm README stays below the 64 KiB limit", () => {
  const readme = readFileSync(resolve(import.meta.dir, "..", "README.md"), "utf8");
  expect(Buffer.byteLength(readme, "utf8")).toBeLessThan(65536);
});
