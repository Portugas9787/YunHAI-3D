import { once } from 'node:events';
import { loadConfig } from './config.mjs';
import { startGateway } from './gateway.mjs';
import { patchFrontendVisualContext } from './frontend-visual-context-patch.mjs';
import { installIvasTransport } from './ivas-transport.mjs';
import { arSocketPath, createArRelay, installArFrontend, startArPreview } from './yunhai-ar-web.mjs';

const arPort = Number(process.env.YUNHAI_AR_WORKER_PORT || 0);
if (process.argv.includes('--preview')) {
  const enableIvas = process.env.YUNHAI_PREVIEW_IVAS === '1';
  const paired = process.env.YUNHAI_PREVIEW_PAIRED === '1';
  if (enableIvas && !process.env.YUNHAI_IVAS_LIBRARY) throw new Error('Set YUNHAI_IVAS_LIBRARY for IVAS preview');
  if (paired && !enableIvas) throw new Error('Paired preview requires YUNHAI_PREVIEW_IVAS=1');
  const server = await startArPreview({
    port: Number(process.env.YUNHAI_PREVIEW_PORT || 3102),
    workerPort: arPort || 8766,
    enableIvas,
    publicOrigin: paired ? (process.env.YUNHAI_PUBLIC_ORIGIN ?? '') : undefined,
  });
  await once(server, 'listening');
  console.log('Preview ready on', server.address());
} else {
  const relay = arPort ? createArRelay(arPort) : null;
  const enableIvas = Boolean(arPort && process.env.YUNHAI_IVAS_LIBRARY);
  await installIvasTransport(enableIvas ? arPort : 0);
  await patchFrontendVisualContext();
  await installArFrontend({ enableGuide: Boolean(relay), enableIvas });
  const app = await startGateway(loadConfig());
  if (relay) {
    const upstream = app.server.listeners('upgrade');
    app.server.removeAllListeners('upgrade');
    app.server.on('upgrade', (req, socket, head) => {
      if (req.url?.split('?')[0] === arSocketPath) relay.upgrade(req, socket, head);
      else for (const handle of upstream) handle.call(app.server, req, socket, head);
    });
  }
  console.log('YunHAI 3D gateway listening on', app.server.address());
  for (const signal of ['SIGINT', 'SIGTERM']) process.once(signal, async () => {
    relay?.close();
    await app.close();
  });
}
