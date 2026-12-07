import { randomUUID } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import WebSocket from 'ws';

const attachHook = Symbol.for('yunhai.ivas.attach');
const outputHook = Symbol.for('yunhai.ivas.output');
const maxBuffered = 512 * 1024;
export const audioSessionPattern = /^[0-9a-f]{32}$/;

// The pinned Gateway authenticates the peer before the IVAS hook is called.
export async function installIvasTransport(port) {
  if (!port) return;
  const file = new URL('../transport/gateway-client-transport.mjs',
    import.meta.resolve('qwen-audio-agent/gateway-application'));
  const source = await readFile(file, 'utf8');
  let patched = source;
  for (const [anchor, replacement] of [
    ['function send(ws, event) {\n  if (ws.readyState !== WebSocket.OPEN) return',
      'function send(ws, event) {\n  if (ws.readyState !== WebSocket.OPEN) return\n'
        + '  if (ws[Symbol.for("yunhai.ivas.output")]?.(event)) return'],
    ["    ws.on('message', raw => {",
      '    const yunhaiAudio = globalThis[Symbol.for("yunhai.ivas.attach")]?.(ws, url)\n'
        + "    const onMessage = yunhaiAudio || (listener => ws.on('message', listener))\n    onMessage(raw => {"],
  ]) {
    if (patched.includes(replacement)) continue;
    if (patched.split(anchor).length !== 2) throw new Error('Review the IVAS transport hook for this Gateway version');
    patched = patched.replace(anchor, replacement);
  }
  if (patched !== source) await writeFile(file, patched);
  globalThis[attachHook] = (ws, url) => attachIvas(ws, url, port);
}

export function attachIvas(ws, url, port) {
  if (url.searchParams.get('audioMode') !== 'ISM') return;
  const key = url.searchParams.get('audioSession') ?? '';
  return receive => {
    if (!audioSessionPattern.test(key)) {
      ws.close(1008, 'Invalid audio session');
      return;
    }
    const worker = new WebSocket(`ws://127.0.0.1:${port}/yunhai-audio/v1?audioSession=${key}`, {
      perMessageDeflate: false, maxPayload: 64 * 1024, handshakeTimeout: 3000,
    });
    let ready = false;
    let pending = [];
    let pendingBytes = 0;
    const close = () => {
      if (ws.readyState === WebSocket.OPEN) ws.close(1011, 'IVAS audio service unavailable');
      worker.terminate();
    };
    function send(target, data, binary) {
      if (target.readyState !== WebSocket.OPEN || target.bufferedAmount > maxBuffered) {
        close();
        return;
      }
      target.send(data, { binary }, error => { if (error) close(); });
    }
    function control(event) {
      const data = JSON.stringify(event);
      if (ready) send(worker, data, false);
      else if ((pendingBytes += Buffer.byteLength(data)) > maxBuffered) close();
      else pending.push(data);
    }
    ws[outputHook] = event => {
      if (event.type === 'audio.delta') {
        control({ type: 'reply.audio', responseId: event.responseId, sampleRate: event.sampleRate ?? 24000, audio: event.audio });
        return true;
      }
      if (event.type === 'audio.done') {
        control({ type: 'reply.done', responseId: event.responseId });
        return true;
      }
      if (event.type === 'playback.clear' || event.type === 'response.interrupted') {
        control({ type: 'reply.clear' });
      }
      return false;
    };
    ws.once('close', () => {
      delete ws[outputHook];
      worker.terminate();
    });
    worker.on('error', close);
    worker.on('close', close);
    worker.on('message', (data, binary) => {
      if (binary) {
        if (!ready) return close();
        send(ws, data, true);
        return;
      }
      let event;
      try { event = JSON.parse(data); } catch { return close(); }
      if (event.type === 'yunhai.audio.ready') {
        if (ready || event.codec !== 'IVAS' || event.mode !== 'ISM' || event.pt !== 96 ||
            event.clock !== 16000 || event.ptime !== 20) return close();
        ready = true;
        send(ws, data, false);
        for (const message of pending) send(worker, message, false);
        pending = [];
        pendingBytes = 0;
      } else if (!ready) {
        close();
      } else if (event.type === 'mic.pcm') {
        receive(Buffer.from(JSON.stringify({ type: 'input_audio_buffer.append', event_id: randomUUID(), audio: event.audio })));
      } else {
        send(ws, data, false);
      }
    });
    ws.on('message', (data, binary) => {
      if (binary) {
        if (!ready || data.length < 12 || data.length > 512) {
          ws.close(1008, 'Invalid or unnegotiated IVAS RTP');
          return;
        }
        send(worker, data, true);
        return;
      }
      let event;
      try { event = JSON.parse(data); } catch { receive(data); return; }
      if (event?.type === 'input_audio_buffer.append' || event?.type === 'audio.append') {
        ws.close(1008, 'IVAS RTP required for microphone audio');
        return;
      }
      if (event?.type === 'response.cancel' || event?.type === 'interrupt') control({ type: 'reply.clear' });
      receive(data);
    });
  };
}
