#include <ivas/ivas.h>
#include <math.h>
#include <stdlib.h>

enum { sample_rate = 48000, frame_samples = 960, payload_type = 96 };
enum { bitrate = 64000, frame_bits = bitrate / 50, au_bytes = frame_bits / 8 };

typedef struct {
    IVAS_ENC_HANDLE codec;
    IVAS_RTP_PACK_HANDLE rtp;
} Encoder;

void yunhai_encoder_close(Encoder *encoder)
{
    if (!encoder) return;
    IVAS_RTP_PACK_Close(&encoder->rtp);
    IVAS_ENC_Close(&encoder->codec);
    free(encoder);
}

Encoder *yunhai_encoder_open(uint32_t ssrc, uint16_t sequence)
{
    Encoder *encoder = calloc(1, sizeof(*encoder));
    if (!encoder) return NULL;
    IVAS_ENC_DTX_CONFIG dtx = IVAS_ENC_GetDefaultDtxConfig();
    IVAS_RTP_PACK_CONFIG config = {1};
    dtx.enabled = false;
    if (IVAS_ENC_Open(&encoder->codec) != IVAS_ERR_OK ||
        IVAS_ENC_ConfigureForObjects(encoder->codec, sample_rate, bitrate, true,
            IVAS_ENC_BANDWIDTH_FB, dtx, 1, true) != IVAS_ERR_OK ||
        IVAS_RTP_PACK_Open(&encoder->rtp, &config) != IVAS_ERR_OK ||
        IVAS_RTP_PACK_UpdateHeader(encoder->rtp, payload_type, sequence, ssrc,
            0, NULL, 0, 0, NULL) != IVAS_ERR_OK) {
        yunhai_encoder_close(encoder);
        return NULL;
    }
    return encoder;
}

int yunhai_encode(Encoder *encoder, int16_t *pcm, float azimuth, float elevation,
                  float radius, uint8_t *output, size_t capacity)
{
    uint8_t au[au_bytes];
    uint16_t bits = 0;
    uint32_t frames = 0;
    IVAS_ISM_METADATA metadata = {0};
    metadata.azimuth = azimuth;
    metadata.elevation = elevation;
    metadata.radius = radius;
    metadata.gainFactor = 1.0f;
    if (!encoder || !isfinite(azimuth) || !isfinite(elevation) || !isfinite(radius) ||
        IVAS_ENC_FeedObjectMetadata(encoder->codec, 0, metadata) != IVAS_ERR_OK ||
        IVAS_ENC_EncodeFrameToCompact(encoder->codec, pcm, frame_samples, au, &bits) != IVAS_ERR_OK ||
        bits != frame_bits) return -1;
    IVAS_DATA_BUFFER frame = {sizeof(au), sizeof(au), au};
    IVAS_DATA_BUFFER packet = {capacity, 0, output};
    if (IVAS_RTP_PACK_PushFrame(encoder->rtp, IVAS_RTP_IVAS, NULL, &frame) != IVAS_ERR_OK ||
        IVAS_RTP_PACK_GetPacket(encoder->rtp, &packet, &frames) != IVAS_ERR_OK ||
        frames != 1) return -1;
    return (int)packet.length;
}

typedef struct {
    IVAS_DEC_HANDLE codec;
    IVAS_RTP_UNPACK_HANDLE rtp;
    int channels;
} Decoder;

void yunhai_decoder_close(Decoder *decoder)
{
    if (!decoder) return;
    IVAS_RTP_UNPACK_Close(&decoder->rtp);
    IVAS_DEC_Close(&decoder->codec);
    free(decoder);
}

static Decoder *decoder_open(IVAS_AUDIO_CONFIG layout, int channels)
{
    Decoder *decoder = calloc(1, sizeof(*decoder));
    if (!decoder) return NULL;
    decoder->channels = channels;
    IVAS_RTP_UNPACK_CONFIG config = {1};
    if (IVAS_DEC_Open(&decoder->codec, IVAS_DEC_MODE_IVAS) != IVAS_ERR_OK ||
        IVAS_DEC_Configure(decoder->codec, sample_rate, layout,
            IVAS_RENDER_NUM_SUBFR_20MS, false, false, false, false,
            IVAS_HEAD_ORIENT_TRK_NONE, false, IVAS_ROOM_SIZE_AUTO, false, 0.0f,
            false, IVAS_DEFAULT_AEID, false, false) != IVAS_ERR_OK ||
        IVAS_RTP_UNPACK_Open(&decoder->rtp, &config) != IVAS_ERR_OK) {
        yunhai_decoder_close(decoder);
        return NULL;
    }
    return decoder;
}

Decoder *yunhai_decoder_open(void)
{
    return decoder_open(IVAS_AUDIO_CONFIG_BINAURAL, 2);
}

Decoder *yunhai_decoder_open_mono(void)
{
    return decoder_open(IVAS_AUDIO_CONFIG_MONO, 1);
}

int yunhai_decode(Decoder *decoder, uint8_t *data, size_t length, int16_t *pcm)
{
    if (!decoder || length < 12 || length > 512 ||
        data[0] != 0x80 || (data[1] & 127) != payload_type) return -1;
    uint8_t au[au_bytes];
    uint16_t serial[frame_bits];
    IVAS_DATA_BUFFER packet = {length, length, data};
    IVAS_DATA_BUFFER frame = {sizeof(au), 0, au};
    IVAS_RTP_CODEC codec;
    IVAS_RTP_SR_INFO split = {0};
    IVAS_BIN_RENDERER_TYPE primary, secondary;
    IVAS_AUDIO_CONFIG hrtf;
    IVAS_DEC_BS_FORMAT format;
    uint16_t objects;
    uint32_t frames, pi, requests;
    int16_t bits;
    bool lost, amr, restart;
    if (IVAS_RTP_UNPACK_PushPacket(decoder->rtp, &packet, &frames, &pi, &requests) != IVAS_ERR_OK ||
        frames != 1 || pi || requests ||
        IVAS_RTP_UNPACK_PullFrame(decoder->rtp, &codec, &split, &frame, &bits,
            NULL, NULL, &lost, &amr) != IVAS_ERR_OK ||
        codec != IVAS_RTP_IVAS || split.valid || lost || amr ||
        bits != frame_bits || frame.length != sizeof(au)) return -1;
    for (unsigned int i = 0; i < frame_bits; ++i) {
        serial[i] = (au[i / 8] >> (7 - i % 8)) & 1u;
    }
    if (IVAS_DEC_FeedFrame_Serial(decoder->codec, serial, bits, 0) != IVAS_ERR_OK ||
        IVAS_DEC_ReadFormat(decoder->codec, &primary, &secondary, &hrtf) != IVAS_ERR_OK ||
        IVAS_DEC_isRestartNeeded(decoder->codec, &restart) != IVAS_ERR_OK ||
        (restart && IVAS_DEC_Restart(decoder->codec, IVAS_DEC_MODE_IVAS) != IVAS_ERR_OK) ||
        IVAS_DEC_GetSamplesDecoder(decoder->codec, NULL) != IVAS_ERR_OK ||
        IVAS_DEC_GetFormat(decoder->codec, &format) != IVAS_ERR_OK || format != IVAS_DEC_BS_OBJ ||
        IVAS_DEC_GetNumObjects(decoder->codec, &objects) != IVAS_ERR_OK || objects != 1 ||
        IVAS_DEC_PrepareRenderer(decoder->codec) != IVAS_ERR_OK) return -1;
    int16_t rendered = 0;
    bool next = false;
    while (rendered < frame_samples) {
        int16_t count = 0;
        if (IVAS_DEC_GetSamplesRenderer(decoder->codec, frame_samples - rendered,
                IVAS_DEC_PCM_INT16, pcm + rendered * decoder->channels, &count, &next) != IVAS_ERR_OK ||
            count <= 0 || count > frame_samples - rendered) return -1;
        rendered += count;
        if (next && rendered != frame_samples) return -1;
    }
    return rendered;
}
