// Adapt the locally installed integration. Every edit is checked against its pinned revision.
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const root = resolve(process.argv[2]);
async function rewrite(file, edits) {
  const path = resolve(root, file);
  let text = await readFile(path, 'utf8');
  for (const [before, after] of edits) {
    if (text.includes(after)) continue;
    if (text.split(before).length !== 2) throw Error('Unexpected upstream source in ' + file);
    text = text.replace(before, after);
  }
  await writeFile(path, text);
}
await rewrite('src/gateway.mjs', [
  ["application.start({ host: '0.0.0.0'", "application.start({ host: '127.0.0.1'"],
  ['media = await startMediaServer({ port:', "media = await startMediaServer({ host: '127.0.0.1', port:"],
]);
await rewrite('src/config.mjs', [
  ['mode, model, realtimeBaseUrl, port,', 'mode, model, realtimeBaseUrl, realtimeVoice: env.QWEN_OMNI_REALTIME_VOICE?.trim(), port,'],
  ['DASHSCOPE_API_KEY: config.apiKey,', 'DASHSCOPE_API_KEY: config.apiKey,\n    ...(config.realtimeVoice ? { QWEN_OMNI_REALTIME_VOICE: config.realtimeVoice } : {}),'],
]);
await writeFile(resolve(root, 'prompts/TIME_LOCATION.md'), 'current_date="{{current_date}}"\n');
