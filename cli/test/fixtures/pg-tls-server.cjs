// A minimal Postgres server for TLS tests with trust authentication.
// Usage: node pg-tls-server.cjs <cert>|none|silent|close|error [address]
// With a certificate name it accepts TLS with tls/<cert>.pem; with "none" it
// answers "N" to SSLRequest, as a server without ssl=on; with "silent" it never
// answers; with "close" it closes each connection at once; with "error" it
// answers "E" to SSLRequest. It listens on address (default 127.0.0.1) and prints
// its port, then "tls", "plain", "silent", "closed" or "error" once per session,
// "sni <name>" for the TLS server name the client sends,
// and "startup" for each startup packet it reads. It exits when stdin closes.
const { readFileSync } = require("node:fs");
const { createServer } = require("node:net");
const { createSecureContext, TLSSocket } = require("node:tls");

const certName = process.argv[2];
const secureContext = ["none", "silent", "close", "error"].includes(certName) ? null : createSecureContext({
  cert: readFileSync(`${__dirname}/tls/${certName}.pem`),
  key: readFileSync(`${__dirname}/tls/${certName}-key.pem`),
});
const SSL_REQUEST = 80877103;

function message(type, body) {
  const header = Buffer.alloc(5);
  header.write(type, 0);
  header.writeInt32BE(body.length + 4, 1);
  return Buffer.concat([header, body]);
}
const int32 = (n) => { const b = Buffer.alloc(4); b.writeInt32BE(n); return b; };
const ready = message("Z", Buffer.from("I"));

// Reads length-prefixed messages; the startup packet has no type byte.
function session(stream, kind) {
  console.log(kind);
  let buf = Buffer.alloc(0);
  let started = false;
  stream.on("data", (chunk) => {
    buf = Buffer.concat([buf, chunk]);
    for (;;) {
      if (!started) {
        if (buf.length < 4 || buf.length < buf.readInt32BE(0)) return;
        buf = buf.subarray(buf.readInt32BE(0));
        started = true;
        console.log("startup");
        stream.write(Buffer.concat([message("R", int32(0)), ready]));
        continue;
      }
      if (buf.length < 5 || buf.length < 1 + buf.readInt32BE(1)) return;
      const type = String.fromCharCode(buf[0]);
      buf = buf.subarray(1 + buf.readInt32BE(1));
      if (type === "X") { stream.end(); return; }
    }
  });
}

const sockets = new Set();
const server = createServer((socket) => {
  sockets.add(socket);
  socket.on("error", () => {});
  socket.on("close", () => sockets.delete(socket));
  if (certName === "close") {
    console.log("closed");
    socket.end();
    return;
  }
  socket.once("readable", function first() {
    const head = socket.read(8);
    if (head === null) { socket.once("readable", first); return; }
    if (head.readInt32BE(0) !== 8 || head.readInt32BE(4) !== SSL_REQUEST) {
      socket.unshift(head);
      session(socket, "plain");
      return;
    }
    if (certName === "silent" || certName === "error") {
      if (certName === "error") socket.write("E");
      session(socket, certName);
      return;
    }
    if (!secureContext) {
      socket.write("N");
      session(socket, "plain");
      return;
    }
    socket.write("S");
    const SNICallback = (name, callback) => { console.log(`sni ${name}`); callback(null, secureContext); };
    const tls = new TLSSocket(socket, { isServer: true, secureContext, SNICallback });
    tls.on("error", () => {});
    session(tls, "tls");
  });
});
server.listen(0, process.argv[3] || "127.0.0.1", () => console.log(server.address().port));
process.stdin.on("end", () => {
  for (const socket of sockets) socket.destroy();
  server.close(() => process.exit(0));
});
process.stdin.resume();
