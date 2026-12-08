import { expect, test } from "bun:test";
import { readFileSync } from "fs";
import { resolve } from "path";
import yaml from "js-yaml";

// UAT 2026-10-01: a dev tag published the CLI to npm before its Docker images
// existed, so `pgai mon local-install` (which pulls images of the CLI's version)
// failed for whoever installed it first. npm publishes only after the images.
const ci = yaml.load(readFileSync(resolve(import.meta.dir, "..", "..", ".gitlab-ci.yml"), "utf8")) as Record<string, any>;

test("npm publish waits for the Docker images of the same tag", () => {
  // ...and after the stack made of those images has passed the smoke test.
  expect(ci["cli:npm:publish"].needs).toEqual([
    { job: "docker:publish:images", artifacts: false },
    { job: "release:compose:smoke", artifacts: false },
  ]);
  // Same tags, so the jobs it waits for always exist in the pipeline.
  expect(ci["cli:npm:publish"].rules).toEqual(ci["docker:publish:images"].rules);
  expect(ci["cli:npm:publish"].rules).toEqual(ci["release:compose:smoke"].rules);
});

test("cli:npm:publish and cli:npm:promote-latest accept X.Y.Z-preN and X.Y.Z-pre.N tags", () => {
  const publishScript: string = ci["cli:npm:publish"].script.join("\n");
  const promoteScript: string = ci["cli:npm:promote-latest"].script.join("\n");
  const promoteRuleIf: string = ci["cli:npm:promote-latest"].rules[1].if;

  const preMatch = publishScript.match(/grep -Eq '([^']+)'[^\n]*\n\s*DIST_TAG="pre"/);
  expect(preMatch).not.toBeNull();
  const publishPreRe = new RegExp(preMatch![1]);
  expect(publishPreRe.test("4.0.0-pre7")).toBe(true);
  expect(publishPreRe.test("4.0.0-pre.7")).toBe(true);
  expect(publishPreRe.test("4.0.0-rc.1")).toBe(false);
  expect(publishPreRe.test("4.0.0-pre")).toBe(false);

  const promoteScriptMatch = promoteScript.match(/grep -Eq '([^']+)'/);
  expect(promoteScriptMatch).not.toBeNull();
  const promoteScriptRe = new RegExp(promoteScriptMatch![1]);

  const promoteRuleMatch = promoteRuleIf.match(/=~ \/(.+)\//);
  expect(promoteRuleMatch).not.toBeNull();
  const promoteRuleRe = new RegExp(promoteRuleMatch![1]);

  for (const tag of ["4.0.0-pre7", "4.0.0-pre.7", "v4.0.0-pre7", "v4.0.0-pre.7", "0.17.0-rc.3", "v0.17.0-rc.3"]) {
    expect(promoteRuleRe.test(tag)).toBe(true);
    expect(promoteScriptRe.test(tag.replace(/^v/, ""))).toBe(true);
  }
  for (const tag of ["4.0.0", "4.0.0-beta.1", "4.0.0-dev.1", "4.0.0-pre", "helm-v1.0.0"]) {
    expect(promoteRuleRe.test(tag)).toBe(false);
    expect(promoteScriptRe.test(tag.replace(/^v/, ""))).toBe(false);
  }
});
