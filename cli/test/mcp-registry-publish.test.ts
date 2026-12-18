import { describe, expect, test } from 'bun:test';
import { mkdtempSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { load } from 'js-yaml';

interface Step { name: string; run?: string; if?: string; uses?: string }
interface Workflow {
  on: { workflow_dispatch: { inputs: { version: { type: string }; dry_run: { type: string; default: boolean } } }; release: { types: string[] } };
  permissions: Record<string, string>;
  jobs: { publish: { steps: Step[] } };
}
const root = join(import.meta.dir, '../..');
const yaml = readFileSync(join(root, '.github/workflows/mcp-registry-publish.yml'), 'utf8');
const workflow = load(yaml) as Workflow;
const steps = workflow.jobs.publish.steps;
const script = (name: string) => {
  const run = steps.find(step => step.name === name)?.run;
  if (!run) throw new Error(`Missing script: ${name}`);
  return run;
};

function fixture() {
  const dir = mkdtempSync(join(tmpdir(), 'mcp-registry-test-'));
  writeFileSync(join(dir, 'server.json'), readFileSync(join(root, 'server.json')));
  writeFileSync(join(dir, 'npm'), `#!/usr/bin/env node
const args = process.argv.slice(2);
require('node:fs').appendFileSync(process.env.CALLS, JSON.stringify(args) + '\\n');
if (process.env.MISSING === 'true') process.exit(1);
if (args[2] === 'dist-tags.latest') console.log('4.0.0-pre24');
else if (args[2] === 'version') console.log(JSON.stringify('4.0.0-pre24'));
else if (args[2] === 'mcpName') console.log(JSON.stringify(process.env.MCP_NAME));
else process.exit(2);
`, { mode: 0o755 });
  writeFileSync(join(dir, 'mcp-publisher'), '#!/bin/bash\n[[ "$1" == validate ]]\n', { mode: 0o755 });
  const env = {
    ...process.env, PATH: `${dir}:${process.env.PATH}`, GITHUB_OUTPUT: join(dir, 'outputs'),
    CALLS: join(dir, 'calls'), REQUESTED_VERSION: '', RELEASE_TAG: '', EVENT_NAME: 'workflow_dispatch',
    MCP_NAME: 'io.github.postgres-ai/postgresai', MISSING: 'false', VERSION: '4.0.0-pre24',
  };
  return { dir, env, run: (name: string, overrides = {}) => Bun.spawnSync(['bash', '-c', script(name)], {
    cwd: dir, env: { ...env, ...overrides },
  }), cleanup: () => rmSync(dir, { recursive: true, force: true }) };
}

describe('MCP registry publishing workflow', () => {
  test('parses with minimal permissions, pinned actions and guarded publishing', () => {
    expect(workflow.permissions).toEqual({ 'id-token': 'write', contents: 'read' });
    expect(workflow.on.workflow_dispatch.inputs.version.type).toBe('string');
    expect(workflow.on.workflow_dispatch.inputs.dry_run).toMatchObject({ type: 'boolean', default: false });
    expect(workflow.on.release.types).toEqual(['published']);
    for (const step of steps.filter(step => step.uses)) expect(step.uses).toMatch(/@[a-f0-9]{40}$/);
    for (const name of ['Authenticate and publish', 'Verify published entry']) {
      expect(steps.find(step => step.name === name)?.if).toBe('${{ !inputs.dry_run }}');
    }
    expect(script('Authenticate and publish')).toContain('mcp-publisher login github-oidc\nmcp-publisher publish');
    expect(yaml).not.toMatch(/secrets\.|\u2014/);
  });

  test.each(['', 'pre', '4.0.0-pre24'])('resolves %j to an exact npm version before ownership check', requested => {
    const f = fixture();
    try {
      const result = f.run('Resolve npm version and verify ownership', { REQUESTED_VERSION: requested });
      expect(result.exitCode).toBe(0);
      expect(readFileSync(f.env.GITHUB_OUTPUT, 'utf8')).toBe('version=4.0.0-pre24\n');
      expect(readFileSync(f.env.CALLS, 'utf8')).toContain('["view","postgresai@4.0.0-pre24","mcpName","--json"]');
    } finally { f.cleanup(); }
  });

  test.each([
    { MCP_NAME: 'io.github.someone/other' },
    { MCP_NAME: '' },
    { MISSING: 'true' },
    { REQUESTED_VERSION: 'https://example.org/pkg.tgz' },
    { REQUESTED_VERSION: 'latest\nversion=malicious' },
    { REQUESTED_VERSION: '$(touch injected)' },
    { EVENT_NAME: 'release', RELEASE_TAG: 'v4.0.0-pre23' },
    { EVENT_NAME: 'release', RELEASE_TAG: 'latest' },
  ])('fails closed on invalid or unpublished input: %j', overrides => {
    const f = fixture();
    try { expect(f.run('Resolve npm version and verify ownership', overrides).exitCode).not.toBe(0); }
    finally { f.cleanup(); }
  });

  test('release strips v and overrides manual input', () => {
    const f = fixture();
    try {
      expect(f.run('Resolve npm version and verify ownership', {
        EVENT_NAME: 'release', RELEASE_TAG: 'v4.0.0-pre24', REQUESTED_VERSION: 'ignored',
      }).exitCode).toBe(0);
    } finally { f.cleanup(); }
  });

  test('stamps both versions without changing other manifest fields', () => {
    const f = fixture();
    try {
      expect(f.run('Stamp and validate server manifest').exitCode).toBe(0);
      const expected = JSON.parse(readFileSync(join(root, 'server.json'), 'utf8'));
      expected.version = expected.packages[0].version = f.env.VERSION;
      expect(JSON.parse(readFileSync(join(f.dir, 'server.json'), 'utf8'))).toEqual(expected);
    } finally { f.cleanup(); }
  });

  test('rejects an unexpected manifest identity before validation', () => {
    const f = fixture();
    try {
      writeFileSync(join(f.dir, 'server.json'), JSON.stringify({ name: 'wrong' }));
      expect(f.run('Stamp and validate server manifest').exitCode).not.toBe(0);
    } finally { f.cleanup(); }
  });
});
