import { createServer } from 'node:http';
import { createReadStream } from 'node:fs';
import { copyFile, readFile, readdir, stat, writeFile } from 'node:fs/promises';
import { resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import WebSocket, { WebSocketServer } from 'ws';
import { attachIvas, audioSessionPattern } from './ivas-transport.mjs';
import { createPreviewAccess, isLocalPreviewUpgrade } from './preview-access.mjs';

const dist = fileURLToPath(new URL('../../../web/dist/', import.meta.resolve('qwen-audio-agent/gateway-application')));
const modulePath = '/yunhai-ar.js';
const moduleTag = `<script type="module" src="${modulePath}"></script>\n  `;
export const arSocketPath = '/yunhai-ar/v1';

function withArModule(html) {
  if (html.includes(moduleTag)) return html;
  if (!html.includes('</body>')) throw new Error('yunhai_ar_index_body_missing');
  return html.replace('</body>', moduleTag + '</body>');
}

async function installWebUiPatches() {
  const { version } = JSON.parse(await readFile(resolve(dist, '../../package.json'), 'utf8'));
  if (version !== '2.0.1') throw Error('review_yunhai_web_ui_patches_for_new_upstream');
  const assets = resolve(dist, 'assets');
  const files = (await readdir(assets)).filter(name => /^index-.*\.js$/.test(name));
  const before = 'ct=I.useCallback((ee,be,pe="")=>{be&&st({type:ee,responseId:be,...pe?{reason:pe}:{}})},[st])';
  // Muted replies also send acknowledgements, but only actual playback populates startedResponses.
  const after = 'ct=I.useCallback((ee,be,pe="")=>{if(!be)return;'
    + '(ee===it.PLAYBACK_CANCELLED||At.current.startedResponses.has(be))&&document.dispatchEvent('
    + 'new CustomEvent("yunhai-voice-playback",{detail:{type:ee,responseId:be}}));'
    + 'st({type:ee,responseId:be,...pe?{reason:pe}:{}})},[st])';
  const candidates = await Promise.all(files.map(async name => {
    const path = resolve(assets, name);
    return { path, source: await readFile(path, 'utf8') };
  }));
  const targets = candidates.filter(({ source }) => source.includes(before) || source.includes(after));
  if (targets.length !== 1) throw Error('yunhai_voice_playback_patch_target_changed');
  const { path, source } = targets[0];
  const changes = [
    [before, after],
    ['xi=C(m?"麦克风静音":y?"取消等待":"开启麦克风")', 'xi=C("语音对话")',
      'xi=C(m?"麦克风静音":y?"取消等待":"语音对话")'],
    ['开启麦克风:"Enable microphone",设置:"Settings"', '开启麦克风:"Enable microphone",语音对话:"Voice chat",设置:"Settings"'],
    ['"aria-label":xi,title:Kf?xi:void 0', '"aria-label":xi,"aria-pressed":m,title:Kf?xi:void 0'],
    ['"aria-pressed":S,onClick:()=>{S||Fe.activateAudio(),v(k=>!k)},children:C(S?"关闭视频":"开启视频")',
      '"aria-pressed":S,onClick:()=>{S||Fe.activateAudio(),v(k=>!k)},children:C("视频通话")'],
    ['re||de||!j.current||!V.current)&&!(V.current.readyState',
      're||de||!j.current||!V.current||document.documentElement.dataset.yunhaiGuideActive==="true")&&!(V.current.readyState'],
    ['if(re||!j.current)return;if(r?.(Se,Date.now())===!1)',
      'if(re||!j.current||document.documentElement.dataset.yunhaiGuideActive==="true")return;if(r?.(Se,Date.now())===!1)'],
    ['createSocket:dC,clientType:c', 'createSocket:(...args)=>yunhaiCreateVoiceSocket(dC,...args),clientType:c'],
    ['bi.current=l;const pn=', 'bi.current=l,yunhaiSetVoiceMuted(l);const pn='],
    ['new ee),Le.current.resume().catch(be=>',
      'new ee),yunhaiUseVoiceContext(Le.current),Le.current.resume().catch(be=>',
      'new ee),globalThis.yunhaiVoiceContext?.(Le.current),Le.current.resume().catch(be=>'],
  ];
  let patched = source.replace('bt.connect(globalThis.yunhaiVoiceDestination?.(fe)??fe.destination)', 'bt.connect(fe.destination)');
  for (const [original, replacement, previous] of changes) {
    const matches = [original, previous].filter(anchor => anchor && patched.includes(anchor));
    if (patched.split(replacement).length === 2 && !matches.length) continue;
    if (matches.length !== 1 || patched.split(matches[0]).length !== 2 || patched.includes(replacement)) {
      throw Error('yunhai_web_ui_patch_target_changed');
    }
    patched = patched.replace(matches[0], replacement);
  }
  const voiceImport = 'import{createVoiceSocket as yunhaiCreateVoiceSocket,useVoiceContext as yunhaiUseVoiceContext,setVoiceMuted as yunhaiSetVoiceMuted}from"/yunhai-ivas-audio.js";\n';
  if (patched.startsWith('import{createVoiceSocket as yunhaiCreateVoiceSocket,')) {
    patched = patched.slice(patched.indexOf('\n') + 1);
  }
  patched = voiceImport + patched;
  if (patched !== source) await writeFile(path, patched);
}

export async function installArFrontend({ patchIndex = true, enableGuide = true, enableIvas = false } = {}) {
  await installWebUiPatches();
  await copyFile(new URL('../yunhai_ar/frontend.js', import.meta.url), resolve(dist, 'yunhai-ar.js'));
  await copyFile(new URL('../yunhai_ar/ivas-audio.js', import.meta.url), resolve(dist, 'yunhai-ivas-audio.js'));
  if (enableIvas) {
    await copyFile(new URL('../yunhai_ar/yunhai-ivas.mjs', import.meta.url), resolve(dist, 'yunhai-ivas.js'));
    await copyFile(new URL('../yunhai_ar/yunhai-ivas.wasm', import.meta.url), resolve(dist, 'yunhai-ivas.wasm'));
  }
  if (!patchIndex) return;
  const index = resolve(dist, 'index.html');
  const html = await readFile(index, 'utf8');
  const branded = withArModule(html).replace(/ data-yunhai-(voice-only|ivas)/g, '');
  const flags = enableIvas ? ' data-yunhai-ivas' : enableGuide ? '' : ' data-yunhai-voice-only';
  const patched = branded.replace('<html ', `<html${flags} `);
  if (patched !== html) await writeFile(index, patched);
}

export function removeArFrontend() {
  const index = resolve(dist, 'index.html');
  return readFile(index, 'utf8').then(html => {
    const original = html.replace(moduleTag, '');
    if (original !== html) return writeFile(index, original);
  });
}

export function createArRelay(port, { authorize, showBoundingBox = false } = {}) {
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('invalid YUNHAI_AR_WORKER_PORT');
  const sockets = new WebSocketServer({ noServer: true, maxPayload: 2 * 1024 * 1024, perMessageDeflate: false });
  const locals = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1']);
  sockets.on('connection', (client, request) => {
    const target = new URL(`ws://127.0.0.1:${port}${arSocketPath}`);
    if (showBoundingBox) target.searchParams.set('debug_bbox', '1');
    const session = new URL(request.url, 'http://localhost').searchParams.get('audioSession');
    if (audioSessionPattern.test(session ?? '')) target.searchParams.set('audioSession', session);
    const worker = new WebSocket(target, {
      maxPayload: 2 * 1024 * 1024, perMessageDeflate: false, handshakeTimeout: 3000,
    });
    const stop = () => {
      client.terminate();
      worker.terminate();
    };
    client.on('close', stop);
    client.on('error', stop);
    worker.on('close', (code, reason) => {
      if (client.readyState === WebSocket.OPEN) {
        if (code === 1009 || code >= 3000 && code < 5000) client.close(code, reason);
        else client.close(1011, 'AR worker disconnected');
      }
    });
    worker.on('error', () => {
      if (client.readyState === WebSocket.OPEN) client.close(1011, 'AR worker unavailable');
    });
    worker.on('open', () => {
      if (client.readyState === WebSocket.OPEN) client.send('{"state":"ready"}');
    });
    client.on('message', (packet, binary) => {
      if (!binary || worker.readyState !== WebSocket.OPEN || worker.bufferedAmount > 2 * 1024 * 1024) {
        client.close(1008, 'Invalid video packet');
        return;
      }
      worker.send(packet, { binary });
    });
    worker.on('message', (packet, binary) => {
      if (client.readyState !== WebSocket.OPEN) return;
      if (client.bufferedAmount > 2 * 1024 * 1024) return stop();
      client.send(packet, { binary });
    });
  });
  return {
    upgrade(request, socket, head) {
      const host = request.headers.host;
      const validHost = /^(localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$/i.test(host ?? '');
      const validOrigin = ['http', 'https'].some(scheme => request.headers.origin === `${scheme}://${host}`);
      const allowed = authorize
        ? authorize(request)
        : locals.has(socket.remoteAddress) && validHost && validOrigin;
      if (!allowed) {
        socket.end('HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n');
        return;
      }
      sockets.handleUpgrade(request, socket, head, client => sockets.emit('connection', client, request));
    },
    close() {
      for (const client of sockets.clients) client.terminate();
      sockets.close();
    },
  };
}

export async function startArPreview({ port, workerPort, enableIvas = false, publicOrigin }) {
  const access = publicOrigin === undefined ? null : await createPreviewAccess(publicOrigin);
  const authorize = access?.authorizeUpgrade ?? isLocalPreviewUpgrade;
  await installArFrontend({ patchIndex: false, enableIvas });
  const relay = createArRelay(workerPort, { showBoundingBox: true, authorize });
  const audio = enableIvas ? new WebSocketServer({ noServer: true, perMessageDeflate: false, maxPayload: 4096 }) : null;
  const types = new Map([
    ['.html', 'text/html; charset=utf-8'], ['.js', 'text/javascript; charset=utf-8'],
    ['.wasm', 'application/wasm'],
    ['.css', 'text/css; charset=utf-8'], ['.svg', 'image/svg+xml'], ['.png', 'image/png'],
    ['.ico', 'image/x-icon'], ['.woff2', 'font/woff2'],
  ]);
  const handle = async (request, response) => {
    try {
      const { pathname } = new URL(request.url, 'http://localhost');
      if (access && await access.handle(request, response, pathname)) return;
      if (pathname === '/api/health') {
        response.writeHead(200, { 'Content-Type': 'application/json' }).end('{"ok":true,"yunhaiAr":true}');
        return;
      }
      const path = resolve(dist, '.' + decodeURIComponent(pathname === '/' ? '/index.html' : pathname));
      if (!path.startsWith(resolve(dist) + sep)) throw Error('outside frontend');
      const info = await stat(path);
      if (!info.isFile()) throw Error('not an asset');
      const type = types.get(path.slice(path.lastIndexOf('.'))) ?? 'application/octet-stream';
      if (pathname === '/' || pathname === '/index.html') {
        const flags = enableIvas ? ' data-yunhai-preview data-yunhai-ivas-preview ' : ' data-yunhai-preview ';
        const html = withArModule(await readFile(path, 'utf8'))
          .replace(/ data-yunhai-(?:voice-only|ivas-preview|ivas)(?=[\s>])/g, '').replace('<html ', `<html${flags}`);
        response.writeHead(200, {
          'Content-Type': type, 'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer',
        }).end(html);
        return;
      }
      response.writeHead(200, { 'Content-Type': type, 'Content-Length': info.size, 'Cache-Control': 'no-store' });
      createReadStream(path).on('error', () => response.destroy()).pipe(response);
    } catch {
      response.writeHead(404).end();
    }
  };
  const server = createServer(handle);
  server.on('upgrade', (request, socket, head) => {
    const url = /^\/(?!\/)/.test(request.url ?? '') ? URL.parse(request.url, 'http://localhost') : null;
    if (url?.pathname === arSocketPath) return relay.upgrade(request, socket, head);
    const reject = status => socket.end(`HTTP/1.1 ${status}\r\nConnection: close\r\n\r\n`);
    if (!audio || url?.pathname !== '/api/realtime') return reject('503 Service Unavailable');
    if (!authorize(request)) return reject('401 Unauthorized');
    if (url.searchParams.get('audioMode') !== 'ISM' || !audioSessionPattern.test(url.searchParams.get('audioSession') ?? '')) {
      return reject('400 Bad Request');
    }
    audio.handleUpgrade(request, socket, head, peer => {
      peer.on('error', () => peer.terminate());
      attachIvas(peer, url, workerPort)(() => {});
    });
  });
  server.on('close', () => {
    relay.close();
    if (audio) {
      for (const peer of audio.clients) peer.terminate();
      audio.close();
    }
  });
  server.listen(port, '127.0.0.1');
  return server;
}
