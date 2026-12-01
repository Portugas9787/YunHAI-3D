import assert from 'node:assert/strict';
import { test } from 'node:test';
import { spawn, execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { once } from 'node:events';
import { createServer } from 'node:http';
import { request } from 'node:https';
import { createRequire } from 'node:module';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir, homedir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as wait } from 'node:timers/promises';

const run = promisify(execFile);
const runtime = process.env.YUNHAI_GUIDE_RUNTIME || join(process.env.XDG_DATA_HOME || join(homedir(), '.local/share'), 'yunhai-3d/guide');
const ws = createRequire(join(runtime, 'package.json'))('ws');
async function listen(server) {
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return server.address().port;
}
async function freePort() {
  const server = createServer();
  const port = await listen(server);
  await new Promise(done => server.close(done));
  return port;
}

test('pair a browser over trusted HTTPS and transfer a guide frame', { timeout: 65000 }, async t => {
  const dir = await mkdtemp(join(tmpdir(), 'yunhai-pairing-'));
  const backend = createServer((req, res) => {
    res.writeHead(200, { 'content-type': 'application/json' }).end('{}');
  });
  const backendPort = await listen(backend);
  const worker = createServer();
  const arPort = await listen(worker);
  const echo = new ws.WebSocketServer({ server: worker });
  echo.on('connection', peer => peer.on('message', packet => peer.send(packet)));
  const children = [];
  const peers = [];
  t.after(async () => {
    for (const peer of peers) peer.terminate();
    await Promise.all(children.map(async p => {
      if (p.exitCode === null && p.signalCode === null) {
        const done = once(p, 'exit'); p.kill(); await done;
      }
    }));
    for (const s of [echo, worker, backend]) await new Promise(done => s.close(done));
    await rm(dir, { recursive: true, force: true });
  });
  const port = await freePort(), media = await freePort(), tls = await freePort();
  const key = join(dir, 'key.pem'), cert = join(dir, 'cert.pem');
  const domain = 'guide.example.test';
  await run('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '1', '-subj', '/CN=' + domain,
    '-addext', 'subjectAltName=DNS:' + domain, '-keyout', key, '-out', cert]);
  const ca = await readFile(cert);
  const origin = 'https://' + domain + ':' + tls;
  // Resolve only the test domain, without depending on an external DNS service.
  function lookup(host, options, cb) {
    assert.equal(host, domain);
    if (options.all) cb(null, [{ address: '127.0.0.1', family: 4 }]);
    else cb(null, '127.0.0.1', 4);
  }
  const env = Object.fromEntries(['HOME','USER','PATH','SystemRoot','USERPROFILE','TEMP','TMP','TMPDIR','LANG'].filter(k => process.env[k]).map(k => [k, process.env[k]]));
  Object.assign(env, {
    MULTIMODAL_AGENT_PROVIDER_MODE: 'real', QWEN_AUDIO_ENABLE_REAL: '1', DASHSCOPE_API_KEY: 'local-smoke-fixture',
    QWEN_AUDIO_REALTIME_BASE_URL: 'wss://127.0.0.1:1', QWEN_AUDIO_MEMORY_BASE_URL: 'http://127.0.0.1:1',
    ASSISTANT_AGENT_URL: 'http://127.0.0.1:' + backendPort, QWEN_AUDIO_STATE_DIR: dir,
    QWAUDIO_CONFIG_DIR: join(dir, 'config'), QWAUDIO_DATA_DIR: join(dir, 'data'),
    QWAUDIO_STATE_DIR: join(dir, 'state'), QWAUDIO_CACHE_DIR: join(dir, 'cache'),
    QWEN_AUDIO_PORT: String(port), QWEN_AUDIO_MEDIA_PORT: String(media), YUNHAI_AR_WORKER_PORT: String(arPort),
    YUNHAI_PUBLIC_ORIGIN: origin, YUNHAI_BIND: '127.0.0.1', YUNHAI_TLS_KEY: key, YUNHAI_TLS_CERT: cert,
  });
  function start(file) {
    const child = spawn(process.execPath, [join(runtime, 'src', file)], { env, stdio: ['ignore','ignore','pipe'] });
    let error = '';
    child.stderr.on('data', data => { error = (error + data).slice(-1600); });
    children.push(child);
    return () => { if (child.exitCode !== null) throw Error('Service exited: ' + error); };
  }
  const alive = [start('start.mjs'), start('yunhai-ar-lan.mjs')];
  async function get(path, { cookie, body } = {}) {
    const opts = { ca, lookup, method: body ? 'POST' : 'GET', headers: { origin, ...(cookie ? { cookie } : {}), ...(body ? { 'content-type': 'application/json' } : {}) } };
    return new Promise((resolve, reject) => {
      const req = request(origin + path, opts, res => {
        let data = ''; res.setEncoding('utf8'); res.on('data', chunk => { data += chunk; });
        res.on('end', () => resolve({ code: res.statusCode, headers: res.headers, data }));
      });
      req.on('error', reject); req.end(body);
    });
  }
  const readyBy = Date.now() + 40000;
  while (true) {
    for (const check of alive) check();
    if ((await get('/readyz').catch(() => null))?.code === 401) break;
    if (Date.now() > readyBy) throw Error('gateway failed to reach pairing state');
    await wait(200);
  }
  assert.match((await get('/c')).data, /连接并进入/);
  const cli = join(runtime, 'node_modules/qwen-audio-agent/cli/bin/qwenaudio.mjs');
  const { stdout } = await run(process.execPath, [cli, 'gateway','pair','--url','http://127.0.0.1:'+port,'--endpoint',origin,'--name','smoke','--json'], { env });
  const link = new URL(JSON.parse(stdout).connection_code);
  assert.equal(link.origin, origin);
  assert.ok(link.hash.startsWith('#d.'));
  const login = await get('/api/access/session', { body: JSON.stringify({ token: decodeURIComponent(link.hash.slice(3)) }) });
  assert.equal(login.code, 204);
  const cookie = login.headers['set-cookie'].map(value => value.split(';')[0]).join('; ');
  assert.match((await get('/', { cookie })).data, /yunhai-ar\.js/);
  assert.equal((await get('/yunhai-ar.js', { cookie })).code, 200);
  const peer = new ws.WebSocket(origin.replace('https:', 'wss:') + '/yunhai-ar/v1', { ca, origin, lookup, headers: { cookie } });
  peers.push(peer);
  assert.equal(JSON.parse((await once(peer, 'message'))[0]).state, 'ready');
  const received = once(peer, 'message');
  peer.send(Buffer.from([12, 34, 56]));
  assert.deepEqual((await received)[0], Buffer.from([12, 34, 56]));
});
