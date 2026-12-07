import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [loader, capture, microphoneCapture] = process.argv.slice(2);
assert(loader && capture, 'Usage: node check_ivas_wasm.mjs <yunhai-ivas.mjs> <packets> [microphone output]');
const { default: createCodec } = await import(pathToFileURL(resolve(loader)).href);
const codec = await createCodec();
const decoder = codec._yunhai_decoder_open();
const input = codec._malloc(512);
const output = codec._malloc(960 * 4);
const bytes = await readFile(capture);
const energy = [[0, 0], [0, 0]];
let frame = 0;
try {
  assert(decoder && input && output);
  for (let offset = 0; offset < bytes.length; frame++) {
    const size = bytes.readUInt16BE(offset);
    assert(size <= 512 && offset + 2 + size <= bytes.length);
    codec.HEAPU8.set(bytes.subarray(offset + 2, offset + 2 + size), input);
    assert.equal(codec._yunhai_decode(decoder, input, size, output), 960);
    if (frame % 35 > 8) {
      const totals = energy[Math.floor(frame / 35)];
      for (let i = 0; i < 1920; i++) totals[i % 2] += codec.HEAP16[output / 2 + i] ** 2;
    }
    offset += 2 + size;
  }
  assert.equal(frame, 70);
  assert(energy[0][0] > energy[0][1] && energy[1][1] > energy[1][0]);
  console.log('WASM decoded 70 IVAS RTP packets and reproduced both source directions');
} finally {
  codec._yunhai_decoder_close(decoder);
  codec._free(input);
  codec._free(output);
}

if (microphoneCapture) {
  const encoder = codec._yunhai_encoder_open(123456, 65531);
  const pcm = codec._malloc(960 * 2);
  const packet = codec._malloc(512);
  const frames = [];
  try {
    assert(encoder && pcm && packet);
    for (let frame = 0; frame < 12; frame++) {
      for (let index = 0; index < 960; index++) {
        codec.HEAP16[pcm / 2 + index] = Math.round(11000 * Math.sin(2 * Math.PI * 1000 * (frame * 960 + index) / 48000));
      }
      const bytes = codec._yunhai_encode(encoder, pcm, 0, 0, 1, packet, 512);
      assert(bytes >= 12 && bytes <= 512);
      const rtp = Buffer.from(codec.HEAPU8.slice(packet, packet + bytes));
      assert.equal(rtp[1] & 127, 96);
      assert.equal(rtp.readUInt16BE(2), (65531 + frame) & 65535);
      assert.equal(rtp.readUInt32BE(4), frame * 320);
      const length = Buffer.alloc(2);
      length.writeUInt16BE(bytes);
      frames.push(length, rtp);
    }
    await writeFile(microphoneCapture, Buffer.concat(frames));
    console.log('WASM encoded microphone ISM/RTP with front-facing metadata at PT 96');
  } finally {
    codec._yunhai_encoder_close(encoder);
    codec._free(pcm);
    codec._free(packet);
  }
}
