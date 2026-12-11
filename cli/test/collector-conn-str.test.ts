import { expect, test } from "bun:test";
import * as instances from "../lib/instances";

for (const scheme of ["postgres", "postgresql"]) {
  const base = `${scheme}://u:p%40ss@EXAMPLE.com:5432/db`;
  test.each([
    ["", "", false],
    ["?sslmode=require", "?sslmode=require", false],
    ["?channel_binding=require", "", true],
    ["?channel_binding=require&sslmode=require", "?sslmode=require", true],
    ["?sslmode=require&channel_binding=require", "?sslmode=require", true],
    ["?sslmode=require&channel_binding=require&application_name=a%20b", "?sslmode=require&application_name=a%20b", true],
    ["?application_name=a+b%2f~&channel_binding=require#fragment", "?application_name=a+b%2f~#fragment", true],
    ["?channel_binding=&sslmode=require&channel_binding=prefer", "?sslmode=require", true],
    ["?channel%5Fbinding=require&sslmode=require", "?sslmode=require", true],
    ["?application_name=channel_binding%3Drequire", "?application_name=channel_binding%3Drequire", false],
  ])(`${scheme} collector URL: %s`, (query, expected, dropped) => {
    const { uri, value } = instances.splitChannelBinding(base + query);
    expect(uri).toBe(base + expected);
    expect(value !== null).toBe(dropped);
  });
}

test.each(["not a URL", "postgres://u:p@[bad/db?channel_binding=require"])(
  "malformed collector URL is unchanged: %s", (connStr) => {
    expect(instances.splitChannelBinding(connStr)).toEqual({ uri: connStr, value: null });
  },
);

test("collectorConnection falls back to TLS (sslmode=require) when channel_binding=require cert verification fails", async () => {
  const url = "postgres://postgres:secret@svc-1.pg.clickhouse.cloud:5432/postgres?sslmode=require&channel_binding=require";
  const result = await instances.collectorConnection(url, async () => {
    throw Object.assign(new Error("self-signed certificate in certificate chain"), { code: "SELF_SIGNED_CERT_IN_CHAIN" });
  });
  expect(result.url).toBe("postgres://postgres:secret@svc-1.pg.clickhouse.cloud:5432/postgres?sslmode=require");
  expect(result.note).toContain("removed channel_binding and kept TLS (sslmode=require)");
  expect(result.note).toContain("self-signed certificate in certificate chain");
});

test.each([
  ["unset sslmode", "", "sslmode=require"],
  ["prefer", "sslmode=prefer&", "sslmode=require"],
  ["verify-ca", "sslmode=verify-ca&", "sslmode=verify-ca"],
])("collectorConnection keeps TLS (%s) on cert verification failure with channel_binding=require", async (_label, prefix, expectedSsl) => {
  const url = `postgres://postgres:secret@svc-1.pg.clickhouse.cloud:5432/postgres?${prefix}channel_binding=require`;
  const result = await instances.collectorConnection(url, async () => {
    throw Object.assign(new Error("certificate rejected"), { code: "UNABLE_TO_VERIFY_LEAF_SIGNATURE" });
  });
  expect(result.url).not.toContain("channel_binding");
  expect(result.url).toContain(expectedSsl);
  expect(result.note).toContain(`kept TLS (${expectedSsl})`);
});

test.each(["disable", "allow"])("collectorConnection still rejects channel_binding=require with sslmode=%s", async (sslmode) => {
  const url = `postgres://postgres:secret@svc-1.pg.clickhouse.cloud:5432/postgres?sslmode=${sslmode}&channel_binding=require`;
  await expect(instances.collectorConnection(url, async () => {})).rejects.toThrow(`channel_binding=require needs TLS, but sslmode=${sslmode} is set`);
});
