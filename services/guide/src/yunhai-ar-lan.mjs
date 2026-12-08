import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import { request as requestHttp } from 'node:http';
import { createServer as createHttpsServer } from 'node:https';
import { arSocketPath, createArRelay } from './yunhai-ar-web.mjs';

const { gatewayBrowserPairingPage } = await import(new URL(
  '../access/browser-pairing-page.mjs', import.meta.resolve('qwen-audio-agent/gateway-application'),
));
const pairingPage = Buffer.from(gatewayBrowserPairingPage()
  .replace('lang="en"', 'lang="zh-CN"')
  .replace('Connect qwen-audio-agent', '云海体验')
  .replace('Connect to Gateway', '进入云海体验')
  .replace('Ready to connect this browser.', '点击下方按钮，连接当前浏览器。')
  .replace('>Connect</button>', '>连接并进入</button>')
  .replace('This connection code is invalid.', '二维码无效，请重新扫码。')
  .replace('Connecting…', '正在连接…')
  .replace("body.error||'Connection failed'", "'连接失败，请确认二维码有效后重试。'"));

const publicUrl = new URL(process.env.YUNHAI_PUBLIC_ORIGIN);
if (publicUrl.protocol !== 'https:' || publicUrl.username || publicUrl.password ||
    publicUrl.pathname !== '/' || publicUrl.search || publicUrl.hash) {
  throw new Error('Set YUNHAI_PUBLIC_ORIGIN to a full HTTPS origin');
}
const origin = publicUrl.origin;
const hostHeader = publicUrl.host;
const bindHost = process.env.YUNHAI_BIND || '0.0.0.0';
const tlsPort = Number(process.env.YUNHAI_HTTPS_PORT || publicUrl.port || 443);
const voicePort = process.env.YUNHAI_PREVIEW_PAIRED === '1'
  ? Number(process.env.YUNHAI_PREVIEW_PORT || 3102) : Number(process.env.QWEN_AUDIO_PORT || 3101);
const arPort = Number(process.env.YUNHAI_AR_WORKER_PORT || 0);
const [key, cert] = await Promise.all([
  readFile(process.env.YUNHAI_TLS_KEY), readFile(process.env.YUNHAI_TLS_CERT),
]);
const hopHeaders = new Set(['connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
  'proxy-connection', 'te', 'trailer', 'transfer-encoding', 'upgrade']);

function endToEndHeaders(headers) {
  const connectionHeaders = String(headers.connection ?? '').toLowerCase().split(',').map(value => value.trim());
  return Object.fromEntries(Object.entries(headers).filter(([name]) =>
    !hopHeaders.has(name) && !connectionHeaders.includes(name)
    && !/^(forwarded|via|x-real-ip|x-forwarded-.*)$/.test(name)));
}

function gatewayRequest(request, { path = request.url, method = request.method, upgrade = false } = {}) {
  const headers = { ...endToEndHeaders(request.headers), host: hostHeader, 'x-forwarded-proto': 'https' };
  if (upgrade) Object.assign(headers, { connection: 'Upgrade', upgrade: 'websocket' });
  return requestHttp({ hostname: '127.0.0.1', port: voicePort, path, method, headers });
}

const acceptsRequest = request => request.headers.host === hostHeader && /^\/(?!\/)/.test(request.url ?? '')
  && (request.headers.origin === undefined || request.headers.origin === origin);

const server = createHttpsServer({ key, cert }, (request, response) => {
  if (!acceptsRequest(request)) return response.writeHead(403).end();
  if (request.url.split('?')[0] === '/c' && ['GET', 'HEAD'].includes(request.method)) {
    return response.writeHead(200, {
      'Content-Type': 'text/html; charset=utf-8',
      'Content-Length': pairingPage.length,
      'Cache-Control': 'no-store',
      'Referrer-Policy': 'no-referrer',
      'Content-Security-Policy': "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'",
    }).end(request.method === 'HEAD' ? undefined : pairingPage);
  }
  const upstream = gatewayRequest(request);
  response.on('close', () => upstream.destroy());
  upstream.setTimeout(10000, () => upstream.destroy());
  upstream.on('error', () => {
    if (response.headersSent) return response.destroy();
    response.writeHead(503, { 'Content-Type': 'text/plain; charset=utf-8' }).end('完整服务正在启动，请稍后重试。');
  });
  upstream.on('response', upstreamResponse => {
    upstreamResponse.on('error', () => response.destroy());
    response.writeHead(upstreamResponse.statusCode, endToEndHeaders(upstreamResponse.headers));
    upstreamResponse.pipe(response);
  });
  request.pipe(upstream);
});

const ar = arPort ? createArRelay(arPort, { authorize: () => true }) : null;
server.on('upgrade', (request, socket, head) => {
  socket.on('error', () => socket.destroy());
  function reject(status) {
    if (!socket.destroyed) socket.end(`HTTP/1.1 ${status}\r\nConnection: close\r\nContent-Length: 0\r\n\r\n`);
  }
  if (!acceptsRequest(request) || request.headers.origin !== origin) return reject('403 Forbidden');
  const pathname = request.url.split('?')[0];
  if (ar && pathname === arSocketPath) {
    const check = gatewayRequest(request, { path: '/readyz', method: 'GET' });
    check.setTimeout(3000, () => check.destroy());
    check.on('error', () => reject('503 Service Unavailable'));
    check.on('response', response => {
      response.resume();
      if (socket.destroyed) return;
      if (response.statusCode === 200) ar.upgrade(request, socket, head);
      else reject('401 Unauthorized');
    });
    check.end();
    return;
  }
  if (pathname !== '/api/realtime') return reject('404 Not Found');
  const upstream = gatewayRequest(request, { upgrade: true });
  socket.once('close', () => upstream.destroy());
  upstream.setTimeout(5000, () => upstream.destroy());
  upstream.on('error', () => reject('503 Service Unavailable'));
  upstream.on('response', response => {
    response.resume();
    reject(`${response.statusCode} ${response.statusMessage}`);
  });
  upstream.on('upgrade', (response, gatewaySocket, gatewayHead) => {
    if (socket.destroyed) return gatewaySocket.destroy();
    gatewaySocket.setTimeout(0);
    gatewaySocket.on('error', () => socket.destroy());
    gatewaySocket.once('close', () => socket.destroy());
    socket.once('close', () => gatewaySocket.destroy());
    const headers = [];
    for (let i = 0; i < response.rawHeaders.length; i += 2) {
      headers.push(`${response.rawHeaders[i]}: ${response.rawHeaders[i + 1]}`);
    }
    socket.write(['HTTP/1.1 101 Switching Protocols', ...headers, '', ''].join('\r\n'));
    if (gatewayHead.length) socket.write(gatewayHead);
    if (head.length) gatewaySocket.write(head);
    socket.pipe(gatewaySocket).pipe(socket);
  });
  upstream.end();
});
server.on('close', () => ar?.close());
server.listen(tlsPort, bindHost);
await once(server, 'listening');

console.log(`YunHAI 3D listening on ${bindHost}:${tlsPort} for ${origin}`);
