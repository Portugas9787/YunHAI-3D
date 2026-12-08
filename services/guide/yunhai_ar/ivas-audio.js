const frameSamples = 960;
const packetCapacity = 512;
const sessionBytes = crypto.getRandomValues(new Uint8Array(16));
const session = Array.from(sessionBytes, value => value.toString(16).padStart(2, '0')).join('');
let codecModule, outputContext, activeLink, voiceMuted;

function ivasEnabled() {
  return document.documentElement.hasAttribute('data-yunhai-ivas');
}

export function spatialVideoSession() {
  return ivasEnabled() || document.documentElement.hasAttribute('data-yunhai-ivas-preview') ? session : null;
}

export function useVoiceContext(context) {
  if (!outputContext || outputContext.state === 'closed') outputContext = context;
  if (outputContext !== context && outputContext.state === 'suspended') outputContext.resume().catch(() => {});
}

export function setVoiceMuted(muted) {
  if (voiceMuted === muted) return;
  voiceMuted = muted;
  if (muted && activeLink?.responseId) activeLink.clear(true);
}

export function resumeSpatialOutput() {
  if (!outputContext || outputContext.state === 'closed') outputContext = new AudioContext();
  return outputContext.resume();
}

class IvasLink {
  constructor(socket) {
    this.socket = socket;
    this.sendRaw = socket.send.bind(socket);
    this.sources = new Set();
    this.micSamples = new Int16Array(frameSamples);
    this.micOffset = 0;
    this.pending = [];
    this.outputEnabled = true;
    this.cursor = 0;
    socket.binaryType = 'arraybuffer';
    socket.send = payload => this.transmit(payload);
    socket.addEventListener('message', event => this.receive(event));
    socket.addEventListener('close', () => this.close());
    this.initialized = this.initialize().catch(error => this.fail(error));
  }

  async initialize() {
    codecModule ??= import('/yunhai-ivas.js').then(({ default: createCodec }) => createCodec());
    const codec = await codecModule;
    if (this.closed) return;
    this.codec = codec;
    const ids = crypto.getRandomValues(new Uint32Array(2));
    this.encoder = codec._yunhai_encoder_open(ids[0], ids[1] & 0xffff);
    this.decoder = codec._yunhai_decoder_open();
    this.packet = codec._malloc(packetCapacity);
    this.input = codec._malloc(frameSamples * 2);
    this.output = codec._malloc(frameSamples * 4);
    if (!this.encoder || !this.decoder || !this.packet || !this.input || !this.output) {
      throw new Error('IVAS allocation failed');
    }
    this.flushMicrophone();
  }

  transmit(payload) {
    let event;
    if (typeof payload === 'string') {
      try { event = JSON.parse(payload); } catch { /* Gateway validates control messages. */ }
    }
    if (event?.type === 'input_audio_buffer.append' || event?.type === 'audio.append') {
      try {
        if (this.pending.length >= 50) throw new Error('IVAS negotiation took too long');
        this.pending.push(event.audio);
        this.flushMicrophone();
      } catch (error) { this.fail(error); }
      return;
    }
    let outputEnabled = event?.connection?.output_enabled ?? event?.outputEnabled;
    if (['unmute', 'input.unmute', 'wake'].includes(event?.type)) outputEnabled = true;
    if (event?.type === 'mute' || event?.type === 'sleep') outputEnabled = false;
    if (typeof outputEnabled === 'boolean') {
      this.outputEnabled = outputEnabled;
      if (!outputEnabled && this.responseId) this.clear(true);
    }
    if (['response.cancel', 'interrupt'].includes(event?.type)) this.clear(true);
    this.sendRaw(payload);
  }

  flushMicrophone() {
    if (!this.ready || !this.codec || this.socket.readyState !== WebSocket.OPEN) return;
    const pending = this.pending.splice(0);
    for (const audio of pending) {
      const bytes = Uint8Array.from(atob(audio), character => character.charCodeAt(0));
      if (bytes.length % 2) throw new Error('Invalid microphone PCM');
      const view = new DataView(bytes.buffer);
      for (let offset = 0; offset < bytes.length; offset += 2) {
        const sample = view.getInt16(offset, true);
        const previous = this.previousSample ?? sample;
        this.previousSample = sample;
        this.micSamples[this.micOffset++] = Math.round((previous * 2 + sample) / 3);
        this.micSamples[this.micOffset++] = Math.round((previous + sample * 2) / 3);
        this.micSamples[this.micOffset++] = sample;
        if (this.micOffset === frameSamples) this.sendMicrophoneFrame();
      }
    }
  }

  sendMicrophoneFrame() {
    this.micOffset = 0;
    if (this.socket.bufferedAmount > 128 * 1024) throw new Error('IVAS microphone backpressure');
    const { codec } = this;
    codec.HEAP16.set(this.micSamples, this.input / 2);
    const bytes = codec._yunhai_encode(this.encoder, this.input, 0, 0, 1, this.packet, packetCapacity);
    if (bytes <= 0) throw new Error('IVAS microphone encoding failed');
    this.sendRaw(codec.HEAPU8.slice(this.packet, this.packet + bytes));
  }

  receive(message) {
    let event;
    if (typeof message.data === 'string') {
      try { event = JSON.parse(message.data); } catch { return; }
      if (!event?.type?.startsWith('yunhai.audio.')) return;
    }
    message.stopImmediatePropagation();
    this.initialized.then(() => {
      if (this.closed || !this.codec) return;
      if (event) this.control(event);
      else this.playRtp(message.data);
    }).catch(error => this.fail(error));
  }

  control(event) {
    if (event.type === 'yunhai.audio.ready') {
      if (this.ready || event.codec !== 'IVAS' || event.mode !== 'ISM' || event.pt !== 96 ||
          event.clock !== 16000 || event.ptime !== 20) throw new Error('Unsupported IVAS format');
      this.ready = true;
      this.flushMicrophone();
      this.socket.dispatchEvent(new Event('yunhai-ivas-ready'));
    } else if (event.type === 'yunhai.audio.source') {
      this.clear(true);
      this.source = event.source;
      this.responseId = event.responseId;
    } else if (event.type === 'yunhai.audio.clear') {
      this.clear(true);
    } else if (event.type === 'yunhai.audio.done') {
      this.finish(event.responseId);
    }
  }

  playRtp(data) {
    const { codec } = this;
    const packet = new Uint8Array(data);
    if (!this.ready || packet.length < 12 || packet.length > packetCapacity) throw new Error('Invalid RTP packet');
    const header = new DataView(data);
    const sequence = header.getUint16(2);
    const timestamp = header.getUint32(4);
    const ssrc = header.getUint32(8);
    if (this.rtp && (ssrc !== this.rtp.ssrc || sequence !== ((this.rtp.sequence + 1) & 0xffff) ||
        timestamp !== ((this.rtp.timestamp + 320) >>> 0))) throw new Error('Discontinuous avatar RTP stream');
    this.rtp = { sequence, timestamp, ssrc };
    codec.HEAPU8.set(packet, this.packet);
    if (codec._yunhai_decode(this.decoder, this.packet, packet.length, this.output) !== frameSamples) {
      throw new Error('IVAS binaural decoding failed');
    }
    const context = outputContext;
    if (!this.source || context?.state !== 'running' || (this.responseId && (!this.outputEnabled || voiceMuted))) return;
    const buffer = context.createBuffer(2, frameSamples, 48000);
    const left = buffer.getChannelData(0), right = buffer.getChannelData(1);
    const start = this.output / 2;
    for (let index = 0; index < frameSamples; index++) {
      left[index] = codec.HEAP16[start + index * 2] / 32768;
      right[index] = codec.HEAP16[start + index * 2 + 1] / 32768;
    }
    const node = context.createBufferSource();
    node.buffer = buffer;
    node.connect(context.destination);
    const time = Math.max(context.currentTime + (this.cursor <= context.currentTime ? 0.06 : 0), this.cursor);
    this.cursor = time + buffer.duration;
    this.sources.add(node);
    node.onended = () => { this.sources.delete(node); node.disconnect(); };
    node.start(time);
    if (this.responseId && !this.started && !this.startTimer) {
      this.startTimer = setTimeout(() => {
        this.startTimer = null;
        this.started = true;
        this.receipt('playback.started', this.responseId, true);
      }, Math.max(0, (time - context.currentTime) * 1000));
    }
  }

  receipt(type, responseId, audible = false) {
    if (responseId && this.socket.readyState === WebSocket.OPEN) {
      this.sendRaw(JSON.stringify({ type, responseId, event_id: crypto.randomUUID() }));
    }
    if (audible) document.dispatchEvent(new CustomEvent('yunhai-voice-playback', { detail: { type, responseId } }));
  }

  finish(responseId) {
    if (responseId !== this.responseId) return;
    this.endTimer = setTimeout(() => {
      if (responseId && !this.started) this.receipt('playback.started', responseId);
      this.receipt('playback.ended', responseId, this.started);
      this.clear(false);
    }, Math.max(0, (this.cursor - (outputContext?.currentTime ?? 0)) * 1000));
  }

  clear(cancel) {
    clearTimeout(this.startTimer);
    clearTimeout(this.endTimer);
    if (cancel && this.responseId) this.receipt('playback.cancelled', this.responseId, this.started);
    for (const node of this.sources) { node.stop(); node.disconnect(); }
    this.sources.clear();
    this.cursor = 0;
    this.startTimer = this.endTimer = null;
    this.started = false;
    this.responseId = this.source = undefined;
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    if (activeLink === this) activeLink = null;
    this.clear(true);
    const { codec } = this;
    if (codec) {
      if (this.encoder) codec._yunhai_encoder_close(this.encoder);
      if (this.decoder) codec._yunhai_decoder_close(this.decoder);
      for (const pointer of [this.packet, this.input, this.output]) codec._free(pointer || 0);
    }
  }

  fail(error) {
    console.warn('YunHAI IVAS audio failed', error);
    if (this.socket.readyState < WebSocket.CLOSING) this.socket.close(4000, 'IVAS audio failed');
  }
}

function openIvasSocket(create, address, ...options) {
  const url = new URL(address);
  url.searchParams.set('audioMode', 'ISM');
  url.searchParams.set('audioSession', session);
  const socket = create(url.href, ...options);
  activeLink = new IvasLink(socket);
  return socket;
}

export function createVoiceSocket(create, address, ...options) {
  return ivasEnabled() ? openIvasSocket(create, address, ...options) : create(address, ...options);
}

export function createPreviewVoiceSocket() {
  const url = new URL('/api/realtime', location.href);
  url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return openIvasSocket(address => new WebSocket(address), url);
}
