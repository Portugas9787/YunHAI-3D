import { createPreviewVoiceSocket, resumeSpatialOutput, spatialVideoSession } from '/yunhai-ivas-audio.js';

const assistantName = 'YunHAI 3D';
const mobileLayout = '(max-width: 680px)';
const mobileFraming = matchMedia(mobileLayout);
document.title = assistantName;
document.documentElement.dataset.yunhaiLayout = 'video';
const style = document.createElement('style');
style.textContent = `
  .yunhai-controls { display: inline-flex; gap: 8px; align-items: center; }
  [data-yunhai-preview] header :is(.model-status, .status, .backend) { display: none; }
  [data-yunhai-layout] main.app {
    display: grid;
    grid-template-rows: auto minmax(0, 1fr);
  }
  [data-yunhai-layout] main.app > .workspace {
    display: grid;
    grid-template-rows: minmax(0, 1fr) auto;
    gap: 16px;
    width: 100%;
    height: 100%;
    min-width: 0;
    padding: 16px clamp(14px, 2vw, 32px);
    overflow: auto;
  }
  [data-yunhai-layout] .workspace > :is(.hero, .messages) { display: none; }
  [data-yunhai-layout] .workspace > .multimodal-composer {
    grid-row: 2;
    justify-self: center;
    width: min(100%, 960px);
    min-width: 0;
  }
  [data-yunhai-layout] .workspace > :is(.visual-stream-dock, .yunhai-preview-cameras):not(:empty) {
    grid-row: 1;
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 16px;
    width: 100%;
    min-height: 0;
    margin: 0;
  }
  [data-yunhai-layout] .workspace > :is(.visual-stream-dock, .yunhai-preview-cameras):has(> .yunhai-panel) {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  [data-yunhai-layout] .workspace :is(.visual-stream-dock, .yunhai-preview-cameras) > .camera-stream {
    position: static;
    display: grid;
    grid-template-rows: auto minmax(0, 1fr) auto;
    width: 100%;
    min-width: 0;
    min-height: 0;
    padding: 12px;
    box-shadow: none;
  }
  [data-yunhai-layout] .camera-stream .camera-heading {
    min-height: 24px;
    margin-bottom: 10px;
  }
  [data-yunhai-layout] .camera-stream :is(video, .camera-placeholder, canvas) {
    display: block;
    width: 100%;
    height: 100%;
    max-height: none;
    min-height: 0;
    aspect-ratio: auto;
    object-fit: contain;
    background: #030405;
    border-radius: 10px;
  }
  .yunhai-panel .camera-heading > span { flex: 0 0 auto; }
  .yunhai-panel .camera-heading > p { margin: 0; color: #bcb9c8; font-size: 12px; text-align: right; }

  @media ${mobileLayout} {
    [data-yunhai-layout] main.app > header { height: auto; min-height: 68px; flex-wrap: wrap; padding-block: 10px; }
    [data-yunhai-layout] main.app > .workspace { display: flex; flex-direction: column; padding-inline: 8px; }
    [data-yunhai-layout] .workspace > .multimodal-composer { flex-shrink: 0; align-self: center; margin-top: auto; }
    [data-yunhai-layout] .workspace > :is(.visual-stream-dock, .yunhai-preview-cameras) { flex-shrink: 0; }
    [data-yunhai-layout] .workspace > :is(.visual-stream-dock, .yunhai-preview-cameras):has(> .yunhai-panel) {
      grid-template-columns: minmax(0, 1fr);
    }
    [data-yunhai-layout] .camera-stream :is(video, .camera-placeholder, canvas) {
      height: auto;
      aspect-ratio: 16 / 9;
      object-fit: cover;
      object-position: center;
    }
    [data-yunhai-layout] .workspace :is(.visual-stream-dock, .yunhai-preview-cameras) > .camera-stream { padding: 8px; }
  }
`;
document.head.append(style);

const labels = {
  ready: '等待镜头稳定',
  waiting_stable: '请稳住镜头，等待选定稳定帧',
  camera_moving: '镜头仍在移动，请先稳住手机',
  waiting_features: '画面细节太少，请对准较清晰、有纹理的区域',
  waiting_floor_visibility: '未识别到足够大的地面，请将镜头稍向下并避开遮挡',
  mapping: '稳定帧已选定，请缓慢横移摄像头',
  floor: '已识别地面，正在从三维点云确认落脚位置',
  tracking: '正在导览',
  predicting: '正在跟踪',
  lost: '跟踪丢失，正在恢复定位',
};
const capture = document.createElement('canvas');
const captureContext = capture.getContext('2d', { alpha: false });
const tracking = document.createElement('canvas');
tracking.width = 640;
tracking.height = 360;
const trackingContext = tracking.getContext('2d', { alpha: false, willReadFrequently: true });
const output = document.createElement('canvas');
output.width = 640;
output.height = 360;
output.setAttribute('aria-label', '云海导览合成视频');
const outputContext = output.getContext('2d', { alpha: false });
const panel = document.createElement('section');
panel.className = 'camera-stream yunhai-panel';
panel.setAttribute('aria-label', '云海导览');
const heading = document.createElement('div');
heading.className = 'camera-heading';
const panelTitle = document.createElement('span');
panelTitle.textContent = '云海导览';
const status = document.createElement('p');
status.setAttribute('role', 'status');
heading.append(panelTitle, status);
panel.append(heading, output);
const button = document.createElement('button');
button.type = 'button';
button.className = 'video-toggle yunhai-toggle';
button.textContent = 'AR导览';
button.setAttribute('aria-pressed', 'false');

let session, previewStream, previewCamera, activeReply;
const upstreamCamera = () => document.querySelector('.camera-stream:not(.yunhai-panel):not(.yunhai-preview-source)');
const getCamera = () => upstreamCamera() ?? previewCamera;
const getVideo = () => getCamera()?.querySelector('video');

function mountPanel() {
  const camera = getCamera();
  // Keep the vendor's React-owned camera node under its original parent.
  if (camera && session && camera.nextElementSibling !== panel) camera.after(panel);
}

function stopSound(current) {
  clearTimeout(current.audioTimeout);
  if (!current.sound) return;
  current.sound.node.stop();
  current.sound.node.disconnect();
  current.sound = null;
}

function syncSound(current, playback, frameTime) {
  if (activeReply || current.reply?.startedAt > frameTime || playback?.phase !== 'playing') {
    stopSound(current);
    return;
  }
  const context = current.audioContext;
  const buffer = current.audioBuffer;
  if (!buffer || context.state !== 'running') return;
  const now = context.currentTime;
  const position = playback.position_s;
  const previous = current.sound;
  const drift = previous ? Math.abs(position - (previous.position + now - previous.startedAt)) : Infinity;
  if (drift > .25) {
    stopSound(current);
    const duration = Math.min(buffer.duration, playback.duration_s) - position;
    if (duration <= 0) return;
    const node = context.createBufferSource();
    node.buffer = buffer;
    node.connect(context.destination);
    node.start(now, position, duration);
    current.sound = { node, position, startedAt: now };
  }
  clearTimeout(current.audioTimeout);
  current.audioTimeout = setTimeout(() => stopSound(current), 650);
}

document.addEventListener('yunhai-voice-playback', ({ detail: { type, responseId } }) => {
  if (type === 'playback.started') {
    if (activeReply?.responseId === responseId) return;
    activeReply = { responseId, startedAt: performance.now() / 1000, endedAt: -1 };
    if (session) {
      session.reply = activeReply;
      stopSound(session);
    }
  } else if (activeReply?.responseId === responseId) {
    activeReply.endedAt = performance.now() / 1000;
    activeReply = null;
  }
});

function stop(removePanel = true) {
  delete document.documentElement.dataset.yunhaiGuideActive;
  if (session) {
    const current = session;
    session = null;
    cancelAnimationFrame(current.raf);
    current.socket.close();
    current.previewVoice?.close();
    stopSound(current);
    current.audioContext?.close().catch(() => {});
  }
  if (removePanel) panel.remove();
  button.setAttribute('aria-pressed', 'false');
  button.classList.remove('active');
}

function frameGeometry(videoWidth, videoHeight, landscape) {
  if (!landscape) {
    const scale = Math.min(1, 1280 / videoWidth, 720 / videoHeight);
    return { x: 0, y: 0, sourceWidth: videoWidth, sourceHeight: videoHeight,
      width: Math.max(1, Math.round(videoWidth * scale)), height: Math.max(1, Math.round(videoHeight * scale)) };
  }
  const aspect = 16 / 9;
  const sourceWidth = Math.min(videoWidth, videoHeight * aspect);
  const sourceHeight = sourceWidth / aspect;
  const units = Math.max(1, Math.floor(Math.min(sourceWidth / 16, 80)));
  return { x: (videoWidth - sourceWidth) / 2, y: (videoHeight - sourceHeight) / 2,
    sourceWidth, sourceHeight, width: units * 16, height: units * 9 };
}

function cameraFrame(current, now) {
  if (session !== current) return;
  current.raf = requestAnimationFrame(time => cameraFrame(current, time));
  const video = getVideo();
  if (!video?.srcObject || video.readyState < 2) {
    if (current.hadCamera) stop();
    return;
  }
  current.hadCamera = true;
  const track = video.srcObject.getVideoTracks()[0];
  if (!track || track.readyState !== 'live' || (current.track && current.track !== track)) {
    stop();
    return;
  }
  current.track = track;
  if (!current.ready || !current.audioNegotiated || current.busy || now - current.sentAt < 32 || video.currentTime === current.videoTime
      || !video.videoWidth || !video.videoHeight) return;
  current.busy = true;
  current.sentAt = now;
  current.videoTime = video.currentTime;
  const { x, y, sourceWidth, sourceHeight, width, height } = frameGeometry(
    video.videoWidth, video.videoHeight, mobileFraming.matches,
  );
  if (capture.width !== width || capture.height !== height) {
    capture.width = width;
    capture.height = height;
  }
  captureContext.drawImage(video, x, y, sourceWidth, sourceHeight, 0, 0, width, height);
  trackingContext.drawImage(capture, 0, 0, tracking.width, tracking.height);
  const rgba = trackingContext.getImageData(0, 0, tracking.width, tracking.height).data;
  const grayscale = new Uint8Array(tracking.width * tracking.height);
  for (let i = 0; i < grayscale.length; i++) {
    const p = i * 4;
    grayscale[i] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2] + 128) >> 8;
  }
  const stamp = new DataView(new ArrayBuffer(12));
  stamp.setFloat64(0, performance.now() / 1000, true);
  const timing = current.replyTiming ? new DataView(new ArrayBuffer(16)) : null;
  if (timing) {
    timing.setFloat64(0, current.reply?.startedAt ?? -1, true);
    timing.setFloat64(8, current.reply?.endedAt ?? -1, true);
  }
  capture.toBlob(async blob => {
    if (session !== current || current.socket.readyState !== WebSocket.OPEN) return;
    if (!blob) { current.busy = false; return; }
    stamp.setUint32(8, blob.size, true);
    const parts = [stamp.buffer, blob, grayscale];
    if (timing) parts.push(timing.buffer);
    current.socket.send(new Blob(parts));
  }, 'image/jpeg', 0.83);
}

async function toggle() {
  if (session) { stop(); return; }
  if (document.documentElement.hasAttribute('data-yunhai-voice-only')) return;
  const audioSession = spatialVideoSession();
  const audioContext = audioSession ? null : new AudioContext();
  const audioReady = (audioSession ? resumeSpatialOutput() : audioContext.resume()).then(() => true, () => false);
  const cameraButton = document.querySelector('.video-toggle:not(.yunhai-toggle):not(.yunhai-preview-toggle)') ?? previewToggle;
  if (!getVideo() && cameraButton) cameraButton.click();
  if (!getCamera()) {
    await new Promise(resolve => requestAnimationFrame(resolve));
  }
  if (!getCamera() || session) {
    audioContext?.close().catch(() => {});
    return;
  }
  outputContext.clearRect(0, 0, output.width, output.height);
  const url = new URL('/yunhai-ar/v1', location.href);
  url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  if (audioSession) url.searchParams.set('audioSession', audioSession);
  const socket = new WebSocket(url);
  socket.binaryType = 'arraybuffer';
  const previewVoice = document.documentElement.hasAttribute('data-yunhai-ivas-preview')
    ? createPreviewVoiceSocket() : null;
  const current = { socket, audioContext, previewVoice, audioNegotiated: !previewVoice,
    sentAt: -Infinity, ready: false, busy: false, reply: activeReply, replyTiming: true };
  session = current;
  // Finish IVAS negotiation before AR frames can place the avatar and start the opening audio.
  previewVoice?.addEventListener('yunhai-ivas-ready', () => { current.audioNegotiated = true; });
  previewVoice?.addEventListener('close', () => fail(current, '空间音频连接已断开，请重新开启导览'));
  document.documentElement.dataset.yunhaiGuideActive = 'true';
  audioReady.then(ready => { if (!ready) current.audioError = true; });
  mountPanel();
  status.textContent = '正在连接本机 AR 服务';
  button.classList.add('active');
  button.setAttribute('aria-pressed', 'true');
  current.raf = requestAnimationFrame(now => cameraFrame(current, now));
  socket.onmessage = async ({ data }) => {
    if (session !== current) return;
    try {
      if (typeof data === 'string') {
        current.ready = JSON.parse(data).state === 'ready';
        status.textContent = labels.ready;
        return;
      }
      const view = new DataView(data);
      const length = view.getUint32(0, true);
      if (length > view.byteLength - 4) throw new Error('Invalid result');
      const metadata = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, length)));
      const payload = data.slice(4 + length);
      if (metadata.kind === 'audio') {
        if (!audioContext) throw new Error('Unexpected audio on the spatial video connection');
        current.replyTiming = metadata.reply_timing === true;
        audioContext.decodeAudioData(payload).then(buffer => { current.audioBuffer = buffer; })
          .catch(() => { current.audioError = true; });
        return;
      }
      const image = await createImageBitmap(new Blob([payload], { type: 'image/jpeg' }));
      if (session === current) {
        if (output.width !== image.width || output.height !== image.height) {
          output.width = image.width;
          output.height = image.height;
        }
        outputContext.drawImage(image, 0, 0);
        if (audioContext) syncSound(current, metadata.playback, metadata.timestamp_s);
        const phase = metadata.playback?.phase;
        const statusText = phase === 'speaking' ? '正在配合语音' : phase === 'holding' ? '停在当前动作'
          : (labels[metadata.state] ?? '正在接收合成视频');
        status.textContent = current.audioError ? statusText + ' · 音轨不可用' : statusText;
        if (metadata.camera_to_world) output.dispatchEvent(new CustomEvent('yunhai-pose', { detail: metadata }));
        current.busy = false;
      }
      image.close();
    } catch {
      fail(current, '合成画面无法解码');
    }
  };
  socket.onclose = event => fail(current, event.code === 4003 ? '本机 AR 服务正在处理另一场导览' : '本机 AR 服务已断开，请重新开启导览');
  socket.onerror = () => fail(current, '无法连接本机 AR 服务');
}

function fail(current, message) {
  if (session !== current) return;
  status.textContent = message;
  stop(false);
}

button.addEventListener('click', toggle);
window.addEventListener('pagehide', () => {
  stop();
  previewStream?.getTracks().forEach(track => track.stop());
});

async function startPreviewCamera() {
  if (previewCamera) {
    stop();
    previewStream?.getTracks().forEach(track => track.stop());
    previewStream = null;
    previewCamera.remove();
    previewCamera = null;
    previewToggle.classList.remove('active');
    previewToggle.setAttribute('aria-pressed', 'false');
    return;
  }
  const camera = document.createElement('section');
  camera.className = 'camera-stream yunhai-preview-source';
  const title = document.createElement('div');
  title.className = 'camera-heading';
  title.textContent = '摄像头';
  const video = document.createElement('video');
  video.autoplay = video.muted = video.playsInline = true;
  video.setAttribute('aria-label', '相机预览');
  camera.append(title, video);
  previewCamera = camera;
  let host = document.querySelector('.yunhai-preview-cameras');
  if (!host) {
    host = document.createElement('div');
    host.className = 'yunhai-preview-cameras';
    (document.querySelector('.workspace') ?? document.body).prepend(host);
  }
  host.append(camera);
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
    });
    if (previewCamera !== camera) { stream.getTracks().forEach(track => track.stop()); return; }
    previewStream = stream;
    video.srcObject = stream;
    previewToggle.classList.add('active');
    previewToggle.setAttribute('aria-pressed', 'true');
  } catch {
    if (previewCamera !== camera) return;
    title.textContent = '无法打开摄像头，请检查浏览器权限';
    if (session) fail(session, '摄像头未打开');
  }
}

const previewToggle = document.createElement('button');
previewToggle.type = 'button';
previewToggle.className = 'video-toggle yunhai-preview-toggle';
previewToggle.textContent = '视频通话';
previewToggle.setAttribute('aria-pressed', 'false');
previewToggle.addEventListener('click', startPreviewCamera);
const developmentPreview = document.documentElement.hasAttribute('data-yunhai-preview');

function mountControls() {
  const header = document.querySelector('main.app > header');
  const avatar = header?.querySelector('.brand > span');
  if (avatar?.textContent === 'V') avatar.textContent = 'Y';
  const brandName = header?.querySelector('.brand > div')?.firstChild;
  if (brandName instanceof Text && brandName.data === 'qwen-audio-agent') brandName.data = assistantName;

  if (document.documentElement.hasAttribute('data-yunhai-voice-only')) return;
  const cameraButton = document.querySelector('.video-toggle:not(.yunhai-toggle):not(.yunhai-preview-toggle)');
  if (cameraButton && !previewCamera) {
    if (cameraButton.nextElementSibling === button) return;
    button.parentElement?.classList.contains('yunhai-controls') && button.parentElement.remove();
    cameraButton.insertAdjacentElement('afterend', button);
  }
  else if (button.isConnected) return;
  else if (developmentPreview) {
    if (!header) return;
    const controls = document.createElement('div');
    controls.className = 'yunhai-controls';
    controls.append(previewToggle, button);
    header.append(controls);
  }
}
new MutationObserver(mountControls).observe(document.getElementById('root'), { childList: true, subtree: true });
mountControls();
