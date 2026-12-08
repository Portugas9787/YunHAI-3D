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
const testIvas = process.env.YUNHAI_TEST_IVAS === '1';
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

async function checkPairing(t, { preview = false } = {}) {
  const ivas = preview || testIvas;
  const dir = await mkdtemp(join(tmpdir(), 'yunhai-pairing-'));
  const backend = createServer((req, res) => {
    res.writeHead(200, { 'content-type': 'application/json' }).end('{}');
  });
  const backendPort = await listen(backend);
  const worker = createServer();
  const arPort = await listen(worker);
  const echo = new ws.WebSocketServer({ server: worker });
  const workerPaths = [];
  const receivedMicrophone = [];
  const downlink = Buffer.from([0x80, 96, 0, 5, 0, 0, 0, 0, 1, 2, 3, 4, 5]);
  echo.on('connection', (peer, request) => {
    workerPaths.push(request.url);
    if (request.url.startsWith('/yunhai-audio/v1?')) {
      peer.send(JSON.stringify({ type: 'yunhai.audio.ready', codec: 'IVAS', mode: 'ISM', pt: 96, clock: 16000, ptime: 20 }));
      peer.on('message', (packet, binary) => {
        if (binary) {
          receivedMicrophone.push(packet);
          peer.send(downlink);
        }
      });
      return;
    }
    peer.on('message', packet => peer.send(packet));
  });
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
  if (ivas) env.YUNHAI_IVAS_LIBRARY = 'enabled-for-transport-test';
  if (preview) {
    delete env.DASHSCOPE_API_KEY;
    Object.assign(env, {
      MULTIMODAL_AGENT_PROVIDER_MODE: 'mock', QWEN_AUDIO_ENABLE_REAL: '0',
      YUNHAI_PREVIEW_IVAS: '1', YUNHAI_PREVIEW_PAIRED: '1', YUNHAI_PREVIEW_PORT: String(port),
      YUNHAI_PREVIEW_ACCESS_DIR: join(dir, 'preview-access'),
    });
  }
  function start(file, ...args) {
    const child = spawn(process.execPath, [join(runtime, 'src', file), ...args], { env, stdio: ['ignore','ignore','pipe'] });
    let error = '';
    child.stderr.on('data', data => { error = (error + data).slice(-1600); });
    children.push(child);
    return () => { if (child.exitCode !== null) throw Error('Service exited: ' + error); };
  }
  const alive = [start('start.mjs', ...(preview ? ['--preview'] : [])), start('yunhai-ar-lan.mjs')];
  async function get(path, { cookie, body, method = body ? 'POST' : 'GET' } = {}) {
    const opts = { ca, lookup, method, headers: { origin, ...(cookie ? { cookie } : {}), ...(body ? { 'content-type': 'application/json' } : {}) } };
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
  const html = (await get('/', { cookie })).data;
  assert.match(html, /yunhai-ar\.js/);
  assert.equal((await get('/yunhai-ar.js', { cookie })).code, 200);
  assert.equal((await get('/yunhai-ivas-audio.js', { cookie })).code, 200);
  if (preview) {
    assert.match(html, /data-yunhai-preview data-yunhai-ivas-preview/);
    const wasm = await get('/yunhai-ivas.wasm', { cookie, method: 'HEAD' });
    assert.equal(wasm.code, 200);
    assert.equal(wasm.headers['content-type'], 'application/wasm');
    assert.equal((await get('/')).code, 401);
    assert.equal((await get('/api/access/devices', { cookie, body: '{}' })).code, 403);
  }
  const peer = new ws.WebSocket(origin.replace('https:', 'wss:') + '/yunhai-ar/v1', { ca, origin, lookup, headers: { cookie } });
  peers.push(peer);
  assert.equal(JSON.parse((await once(peer, 'message'))[0]).state, 'ready');
  const received = once(peer, 'message');
  peer.send(Buffer.from([12, 34, 56]));
  assert.deepEqual((await received)[0], Buffer.from([12, 34, 56]));
  const videoPath = '/yunhai-ar/v1?audioSession=0123456789abcdef0123456789abcdef';
  const spatial = new ws.WebSocket(origin.replace('https:', 'wss:') + videoPath,
    { ca, origin, lookup, headers: { cookie } });
  peers.push(spatial);
  assert.equal(JSON.parse((await once(spatial, 'message'))[0]).state, 'ready');
  assert.deepEqual(workerPaths, ['/yunhai-ar/v1', videoPath]);

  if (ivas) {
    assert.match(html, /data-yunhai-ivas/);
    const audioPath = '/api/realtime?audioMode=ISM&audioSession=0123456789abcdef0123456789abcdef';
    if (preview) {
      const rejected = new ws.WebSocket(origin.replace('https:', 'wss:') + audioPath, { ca, origin, lookup });
      peers.push(rejected);
      const status = await new Promise((resolve, reject) => {
        rejected.on('error', reject);
        rejected.once('unexpected-response', (_, response) => {
          response.resume();
          resolve(response.statusCode);
        });
      });
      assert.equal(status, 401);
    }
    const audio = new ws.WebSocket(origin.replace('https:', 'wss:') + audioPath,
      { ca, origin, lookup, headers: { cookie } });
    peers.push(audio);
    assert.equal(JSON.parse((await once(audio, 'message'))[0]).type, 'yunhai.audio.ready');
    assert.equal(workerPaths.at(-1), '/yunhai-audio/v1?audioSession=0123456789abcdef0123456789abcdef');
    const sample = Buffer.from([0x80, 96, 0, 7, 0, 0, 0, 0, 4, 3, 2, 1, 9]);
    const reply = once(audio, 'message');
    audio.send(sample);
    const [packet, binary] = await reply;
    assert.equal(binary, true);
    assert.deepEqual(packet, downlink);
    assert.deepEqual(receivedMicrophone, [sample]);
    const closed = once(audio, 'close');
    audio.send(JSON.stringify({ type: 'input_audio_buffer.append', audio: 'AAAA' }));
    assert.equal((await closed)[0], 1008);
  }
}

test('pair a browser over trusted HTTPS and transfer a guide frame', { timeout: 65000 },
  t => checkPairing(t));
test('paired phone preview negotiates IVAS without a Qwen account', { timeout: 65000, skip: !testIvas },
  t => checkPairing(t, { preview: true }));
