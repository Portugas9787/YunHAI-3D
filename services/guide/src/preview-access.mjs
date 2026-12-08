import { randomBytes } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

const upstream = import.meta.resolve('qwen-audio-agent/gateway-application');
const { GatewayAccessManager, GatewayDeviceRegistry, isLoopbackRequest } =
  await import(new URL('../access/gateway-access.mjs', upstream));
const { gatewayDeviceConnectionResponse } =
  await import(new URL('../access/device-connection.mjs', upstream));
const { IdentityManager } = await import(new URL('../core/identity.mjs', upstream));

export function isLocalPreviewUpgrade(request) {
  return isLoopbackRequest(request) && request.headers.origin === `http://${request.headers.host}`;
}

function send(response, status, data) {
  response.setHeader('Cache-Control', 'no-store');
  if (!data) return response.writeHead(status).end();
  response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(data));
}

async function readJson(request) {
  const chunks = [];
  let length = 0;
  for await (const chunk of request) {
    length += chunk.length;
    if (length > 4096) return null;
    chunks.push(chunk);
  }
  try {
    const value = JSON.parse(Buffer.concat(chunks).toString('utf8'));
    return value && typeof value === 'object' ? value : null;
  } catch {
    return null;
  }
}

export async function createPreviewAccess(publicOrigin) {
  const origin = URL.parse(publicOrigin ?? '');
  if (origin?.protocol !== 'https:' || origin.pathname !== '/' || origin.username || origin.password ||
      origin.search || origin.hash) throw new Error('Set YUNHAI_PUBLIC_ORIGIN to a full HTTPS origin');

  const state = process.env.YUNHAI_PREVIEW_ACCESS_DIR ||
    join(process.env.XDG_STATE_HOME || join(homedir(), '.local/state'), 'yunhai-3d/preview-access');
  await mkdir(state, { recursive: true, mode: 0o700 });
  const key = join(state, 'session-secret');
  try { await writeFile(key, randomBytes(32).toString('hex'), { flag: 'wx', mode: 0o600 }); }
  catch (error) { if (error.code !== 'EEXIST') throw error; }
  const secret = await readFile(key, 'utf8');
  const identityManager = new IdentityManager({ secret, mode: 'personal' });
  const deviceRegistry = new GatewayDeviceRegistry({ filePath: join(state, 'devices.json') });
  const access = new GatewayAccessManager({ secret, identityManager, deviceRegistry });
  const isPublic = request => request.headers.host === origin.host &&
    request.headers['x-forwarded-proto'] === 'https';
  const localHttp = request => isLoopbackRequest(request) && (request.headers.origin === undefined ||
    request.headers.origin === `http://${request.headers.host}`);
  const publicHttp = request => isPublic(request) && (request.headers.origin === undefined ||
    request.headers.origin === origin.origin);
  const reject = (response, status, error) => send(response, status, { error });

  return {
    authorizeUpgrade(request) {
      return isLocalPreviewUpgrade(request) || Boolean(isPublic(request) &&
        request.headers.origin === origin.origin && access.resolveRemote(request));
    },
    async handle(request, response, pathname) {
      const local = localHttp(request);
      if (pathname === '/api/access/session' && request.method === 'POST') {
        if (!isPublic(request) || request.headers.origin !== origin.origin) {
          reject(response, 403, 'origin not allowed');
        } else {
          const body = await readJson(request);
          const credential = typeof body?.token === 'string' && access.findCredential(body.token);
          if (!credential) reject(response, 401, 'device credential is invalid or revoked');
          else {
            access.issueCookie(response, {
              ownerId: credential.ownerId, credentialId: credential.tokenId,
            }, request);
            send(response, 204);
          }
        }
        return true;
      }

      const device = /^\/api\/access\/devices\/(device_[A-Za-z0-9_-]+)$/.exec(pathname);
      if (pathname === '/api/access/devices' || device) {
        if (!local) reject(response, 403, 'paired devices can only be managed locally');
        else if (device && request.method === 'DELETE') {
          if (deviceRegistry.revoke(device[1])) send(response, 204);
          else reject(response, 404, 'paired device not found');
        } else if (!device && request.method === 'GET') send(response, 200, { devices: deviceRegistry.list() });
        else if (!device && request.method === 'POST') {
          const body = await readJson(request);
          if (!body || (body.endpoint && URL.parse(body.endpoint)?.origin !== origin.origin)) {
            reject(response, 400, 'invalid preview device or endpoint');
          } else {
            const issued = access.issueDeviceCredential({
              device: { type: body.device?.type, label: body.device?.label },
            });
            send(response, 201, gatewayDeviceConnectionResponse({ endpoint: origin.origin, issued }));
          }
        } else reject(response, 405, 'method not allowed');
        return true;
      }

      if (!local && !(publicHttp(request) && access.resolveRemote(request))) {
        reject(response, 401, 'Gateway access authentication required');
        return true;
      }
      if (pathname === '/readyz' && request.method === 'GET') {
        send(response, 200, { ok: true });
        return true;
      }
      return false;
    },
  };
}
