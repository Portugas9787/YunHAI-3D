import { readFile, readdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

// Suppress the upstream WebUI's visual-off prompt, including its initial emission.
export async function patchFrontendVisualContext() {
  const root = fileURLToPath(new URL('../../../', import.meta.resolve('qwen-audio-agent/gateway-application')));
  const { version } = JSON.parse(await readFile(join(root, 'package.json'), 'utf8'));
  if (version !== '2.0.1') throw Error('review_frontend_visual_context_patch_for_new_upstream');
  const assets = join(root, 'web/dist/assets');
  const files = (await readdir(assets)).filter(name => /^index-.*\.js$/.test(name));
  const before = 'Li("media.visual_input.changed",k?"客户端已开启实时视觉输入；仅根据实际收到的最新画面描述当前环境。":"客户端已停止实时视觉输入，当前无法看到新的画面。之前收到的画面仅代表历史，不代表当前环境。")';
  const after = 'k&&Li("media.visual_input.changed","客户端已开启实时视觉输入；仅根据实际收到的最新画面描述当前环境。")';
  const targets = [];
  for (const file of files) {
    const path = join(assets, file);
    const source = await readFile(path, 'utf8');
    if (source.includes(before) || source.includes(after)) targets.push({ path, source });
  }
  if (targets.length !== 1) throw Error('frontend_visual_context_patch_target_changed');
  const { path, source } = targets[0];
  if (source.includes(after) && !source.includes(before)) return;
  if (source.split(before).length !== 2) throw Error('frontend_visual_context_patch_target_changed');
  await writeFile(path, source.replace(before, after));
}
