/* Host and PYNQ-Z2 baseline for the integer filter and CNN (SPEC.md, Task 10.1).
 *
 * Plain C99, no PYNQ and no HLS headers. It reads the same profile blob and vector
 * files as the golden model and exits 0 only when y16, x8, the layer tensors and
 * the score match the expected files exactly.
 *
 * Arithmetic follows the golden model: N1 rounding, the N3 DF2T filter, N4's two
 * shifts, and the N5-N6 convolution, pool, global average and fully connected head.
 * Build on the board with -mcpu=cortex-a9 -mfpu=neon (see the Makefile). This file
 * does not close the Phase 10 gate: benchmarks, Siena and the final report still
 * wait on the hardware gates.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WIN 512
#define MAX_CH 8
#define MAX_COUT 32
#define MAX_T 512
#define MAX_W 8192
#define MAX_BLOB (64 * 1024)
#define MAGIC 0x31505A53u
#define VERSION 1u
#define HEADER_WORDS 9
#define FILTER_WORDS 15

typedef struct {
    int out_ch;
    int k;
    int stride;
    int dilation;
    int pool;
    int pad;
    int cin;
} Layer;

typedef struct {
    uint32_t profile_id;
    int n_channels;
    int arch_id;
    int input_shift;
    int shifts[3];
    int32_t alert_thresh;
    int32_t coeffs[3][5];
    int8_t weight[4][MAX_W];
    int n_weight[4];
    int32_t bias[4][MAX_COUT];
    int n_bias[4];
    Layer layers[3];
} Profile;

static int g_failures;

static void die(const char *msg) {
    fprintf(stderr, "cnn_int: %s\n", msg);
    exit(1);
}

static int64_t rshift_round(int64_t v, int s) {
    if (s <= 0) {
        return v;
    }
    /* (v + 2^(s-1)) >> s, arithmetic, matching golden.fixed.rshift_round. */
    return (v + ((int64_t)1 << (s - 1))) >> s;
}

static int64_t sat_signed(int64_t v, int bits) {
    int64_t lo = -((int64_t)1 << (bits - 1));
    int64_t hi = ((int64_t)1 << (bits - 1)) - 1;
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

static int64_t sat_u8(int64_t v) {
    if (v < 0) {
        return 0;
    }
    if (v > 255) {
        return 255;
    }
    return v;
}

static uint32_t crc32_zlib(const unsigned char *data, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    size_t i;
    int k;
    for (i = 0; i < n; i++) {
        c ^= data[i];
        for (k = 0; k < 8; k++) {
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(c & 1u));
        }
    }
    return ~c;
}

static void check_rounding(void) {
    if (rshift_round(-3, 1) != -1 || rshift_round(3, 1) != 2) {
        die("this compiler does not arithmetic-shift; rshift_round would disagree with the golden model");
    }
    if (crc32_zlib((const unsigned char *)"123456789", 9) != 0xCBF43926u) {
        die("CRC-32 does not match zlib.crc32");
    }
}

static uint32_t rd_u32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int32_t as_i32(uint32_t w) {
    return (int32_t)w;
}

static int conv_out_len(int length, const Layer *layer) {
    int span = layer->dilation * (layer->k - 1);
    return (length + 2 * layer->pad - span - 1) / layer->stride + 1;
}

static int words_for(int count) {
    return (count + 3) / 4;
}

static void set_layers(Profile *p) {
    static const int stacks[3][3][5] = {
        {{16, 7, 2, 1, 2}, {32, 5, 2, 1, 2}, {32, 3, 1, 1, 1}},
        {{16, 7, 2, 1, 2}, {32, 5, 2, 1, 2}, {32, 5, 1, 4, 1}},
        {{16, 31, 2, 1, 2}, {32, 5, 2, 1, 2}, {32, 3, 1, 1, 1}},
    };
    int i;
    int cin = p->n_channels;
    if (p->arch_id < 0 || p->arch_id > 2) {
        die("arch_id is not 0, 1 or 2");
    }
    for (i = 0; i < 3; i++) {
        Layer *layer = &p->layers[i];
        layer->out_ch = stacks[p->arch_id][i][0];
        layer->k = stacks[p->arch_id][i][1];
        layer->stride = stacks[p->arch_id][i][2];
        layer->dilation = stacks[p->arch_id][i][3];
        layer->pool = stacks[p->arch_id][i][4];
        layer->pad = layer->dilation * (layer->k - 1) / 2;
        layer->cin = cin;
        cin = layer->out_ch;
    }
    if (cin != 32) {
        die("the variant does not end at 32 channels");
    }
}

static void unpack_i8(const uint32_t *words, int count, int8_t *out) {
    int i;
    for (i = 0; i < count; i++) {
        int lane = (int)((words[i / 4] >> (8 * (i % 4))) & 0xFFu);
        if (lane >= 128) {
            lane -= 256;
        }
        out[i] = (int8_t)lane;
    }
}

static void load_profile(const char *path, Profile *p) {
    FILE *fp;
    unsigned char buf[MAX_BLOB];
    size_t n;
    uint32_t words[MAX_BLOB / 4];
    size_t nwords;
    size_t pos;
    int i;
    int layer;
    uint32_t total;
    uint32_t crc;

    fp = fopen(path, "rb");
    if (fp == NULL) {
        die("cannot open profile.bin");
    }
    n = fread(buf, 1, sizeof buf, fp);
    if (fgetc(fp) != EOF) {
        die("profile.bin is larger than the loader allows");
    }
    fclose(fp);
    if (n < 4 * (HEADER_WORDS + FILTER_WORDS + 1) || (n % 4) != 0) {
        die("profile.bin has a bad length");
    }
    nwords = n / 4;
    for (i = 0; i < (int)nwords; i++) {
        words[i] = rd_u32(buf + 4 * (size_t)i);
    }
    if (words[0] != MAGIC) {
        die("profile magic is not SZP1");
    }
    if (words[1] != VERSION) {
        die("profile version is not 1");
    }
    total = words[2];
    if (total != nwords) {
        die("profile total_words does not match the file");
    }
    crc = crc32_zlib(buf, n - 4);
    if (crc != words[nwords - 1]) {
        die("profile CRC does not match");
    }
    p->profile_id = words[3];
    p->n_channels = (int)words[4];
    p->arch_id = (int)words[5];
    p->input_shift = (int)words[6];
    if (p->n_channels < 2 || p->n_channels > MAX_CH || (p->n_channels % 2) != 0) {
        die("n_channels is not 2, 4, 6 or 8");
    }
    if (p->input_shift < 0 || p->input_shift > 15) {
        die("input_shift is outside [0, 15]");
    }
    p->shifts[0] = (int)(words[7] & 0xFFu);
    p->shifts[1] = (int)((words[7] >> 8) & 0xFFu);
    p->shifts[2] = (int)((words[7] >> 16) & 0xFFu);
    if ((words[7] >> 24) != 0) {
        die("the layer-shift word has bits set above bit 23");
    }
    p->alert_thresh = as_i32(words[8]);
    set_layers(p);
    pos = HEADER_WORDS;
    for (i = 0; i < 3; i++) {
        int t;
        for (t = 0; t < 5; t++) {
            p->coeffs[i][t] = as_i32(words[pos++]);
        }
    }
    for (layer = 0; layer < 3; layer++) {
        int count = p->layers[layer].out_ch * p->layers[layer].cin * p->layers[layer].k;
        int n_w = words_for(count);
        if (count > MAX_W || pos + (size_t)n_w + (size_t)p->layers[layer].out_ch >= nwords) {
            die("profile weights run past the blob");
        }
        unpack_i8(words + pos, count, p->weight[layer]);
        p->n_weight[layer] = count;
        pos += (size_t)n_w;
        for (i = 0; i < p->layers[layer].out_ch; i++) {
            p->bias[layer][i] = as_i32(words[pos++]);
        }
        p->n_bias[layer] = p->layers[layer].out_ch;
    }
    if (pos + 16 + 2 >= nwords) {
        die("profile is missing the fully connected layer");
    }
    unpack_i8(words + pos, 64, p->weight[3]);
    p->n_weight[3] = 64;
    pos += 16;
    p->bias[3][0] = as_i32(words[pos++]);
    p->bias[3][1] = as_i32(words[pos++]);
    p->n_bias[3] = 2;
    if (pos + 1 != nwords) {
        die("profile length does not match this arch_id and channel count");
    }
}

static int16_t *read_i16_windows(const char *path, int n_windows, int n_ch) {
    FILE *fp;
    size_t n_samples;
    size_t n_words;
    size_t i;
    uint32_t *words;
    int16_t *out;
    long sz;

    fp = fopen(path, "rb");
    if (fp == NULL) {
        die("cannot open an int16 vector file");
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        die("seek failed");
    }
    sz = ftell(fp);
    rewind(fp);
    n_samples = (size_t)n_windows * (size_t)n_ch * (size_t)WIN;
    n_words = n_samples / 2;
    if (sz != (long)(n_words * 4)) {
        die("an int16 vector file has the wrong size");
    }
    words = (uint32_t *)malloc(n_words * sizeof(uint32_t));
    out = (int16_t *)malloc(n_samples * sizeof(int16_t));
    if (words == NULL || out == NULL) {
        die("out of memory");
    }
    if (fread(words, 4, n_words, fp) != n_words) {
        die("short read of an int16 vector file");
    }
    fclose(fp);
    for (i = 0; i < n_words; i++) {
        uint32_t w = words[i];
        out[2 * i] = (int16_t)(w & 0xFFFFu);
        out[2 * i + 1] = (int16_t)((w >> 16) & 0xFFFFu);
    }
    free(words);
    return out;
}

static uint32_t *read_u32_file(const char *path, size_t *n_out) {
    FILE *fp;
    long sz;
    size_t n;
    uint32_t *words;
    size_t i;
    unsigned char *raw;

    fp = fopen(path, "rb");
    if (fp == NULL) {
        die("cannot open a vector file");
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        die("seek failed");
    }
    sz = ftell(fp);
    rewind(fp);
    if (sz < 0 || (sz % 4) != 0) {
        die("a vector file is not a whole number of words");
    }
    n = (size_t)sz / 4;
    raw = (unsigned char *)malloc((size_t)sz);
    words = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (raw == NULL || words == NULL) {
        die("out of memory");
    }
    if (fread(raw, 1, (size_t)sz, fp) != (size_t)sz) {
        die("short read");
    }
    fclose(fp);
    for (i = 0; i < n; i++) {
        words[i] = rd_u32(raw + 4 * i);
    }
    free(raw);
    *n_out = n;
    return words;
}

static void filter_channel(const Profile *p, const int16_t *x16, int64_t state[3][2], int16_t *y16) {
    int t;
    int k;
    for (t = 0; t < WIN; t++) {
        int64_t x = (int64_t)x16[t] << 16;
        for (k = 0; k < 3; k++) {
            int64_t b0 = p->coeffs[k][0];
            int64_t b1 = p->coeffs[k][1];
            int64_t b2 = p->coeffs[k][2];
            int64_t a1 = p->coeffs[k][3];
            int64_t a2 = p->coeffs[k][4];
            int64_t s1 = state[k][0];
            int64_t s2 = state[k][1];
            int64_t y = sat_signed(rshift_round(b0 * x, 24) + s1, 40);
            int64_t new_s1 = sat_signed(rshift_round(b1 * x - a1 * y, 24) + s2, 40);
            int64_t new_s2 = sat_signed(rshift_round(b2 * x - a2 * y, 24), 40);
            state[k][0] = new_s1;
            state[k][1] = new_s2;
            x = y;
        }
        y16[t] = (int16_t)sat_signed(rshift_round(x, 16), 16);
    }
}

static int8_t to_x8(int16_t y, int shift) {
    return (int8_t)sat_signed(rshift_round((int64_t)y, shift), 8);
}

static int8_t w_at(const Profile *p, int layer, int o, int c, int tap) {
    const Layer *L = &p->layers[layer];
    int index = (o * L->cin + c) * L->k + tap;
    return p->weight[layer][index];
}

static void conv_layer(const Profile *p, int layer_i, const int32_t *in, int in_len, int32_t *out, int *out_len) {
    const Layer *L = &p->layers[layer_i];
    int t_out = conv_out_len(in_len, L);
    int pooled = t_out / L->pool;
    int t;
    int o;
    int tap;
    int c;
    int shift = p->shifts[layer_i];
    int32_t acc_row[MAX_T];

    if (t_out > MAX_T || pooled < 1) {
        die("convolution length does not fit the window");
    }
    for (o = 0; o < L->out_ch; o++) {
        for (t = 0; t < t_out; t++) {
            int64_t acc = p->bias[layer_i][o];
            for (tap = 0; tap < L->k; tap++) {
                int i = t * L->stride + tap * L->dilation - L->pad;
                if (i < 0 || i >= in_len) {
                    continue;
                }
                for (c = 0; c < L->cin; c++) {
                    acc += (int64_t)w_at(p, layer_i, o, c, tap) * (int64_t)in[c * in_len + i];
                }
            }
            if (acc < (int64_t)INT32_MIN || acc > (int64_t)INT32_MAX) {
                die("a convolution accumulator left int32");
            }
            acc_row[t] = (int32_t)sat_u8(rshift_round(acc, shift));
        }
        for (t = 0; t < pooled; t++) {
            int32_t m = acc_row[t * L->pool];
            int j;
            for (j = 1; j < L->pool; j++) {
                if (acc_row[t * L->pool + j] > m) {
                    m = acc_row[t * L->pool + j];
                }
            }
            out[o * pooled + t] = m;
        }
    }
    *out_len = pooled;
}

static void infer_window(const Profile *p, const int8_t x8[MAX_CH][WIN], int32_t conv[3][MAX_COUT * MAX_T], int conv_len[3], uint8_t g[32], int32_t *score) {
    int32_t buf_a[MAX_COUT * MAX_T];
    int32_t buf_b[MAX_COUT * MAX_T];
    int32_t *cur;
    int32_t *nxt;
    int len;
    int next_len;
    int layer;
    int ch;
    int t;
    int64_t z0;
    int64_t z1;

    for (ch = 0; ch < p->n_channels; ch++) {
        for (t = 0; t < WIN; t++) {
            buf_a[ch * WIN + t] = (int32_t)x8[ch][t];
        }
    }
    cur = buf_a;
    nxt = buf_b;
    len = WIN;
    for (layer = 0; layer < 3; layer++) {
        conv_layer(p, layer, cur, len, nxt, &next_len);
        conv_len[layer] = next_len;
        memcpy(conv[layer], nxt, (size_t)p->layers[layer].out_ch * (size_t)next_len * sizeof(int32_t));
        cur = nxt;
        nxt = (cur == buf_a) ? buf_b : buf_a;
        len = next_len;
    }
    if (p->layers[2].out_ch != 32 || len != 32) {
        die("conv3 is not 32 by 32, so the head does not apply");
    }
    for (ch = 0; ch < 32; ch++) {
        int64_t sum = 0;
        for (t = 0; t < 32; t++) {
            sum += cur[ch * 32 + t];
        }
        g[ch] = (uint8_t)sat_u8(rshift_round(sum, 5));
    }
    z0 = p->bias[3][0];
    z1 = p->bias[3][1];
    for (ch = 0; ch < 32; ch++) {
        z0 += (int64_t)p->weight[3][ch] * (int64_t)g[ch];
        z1 += (int64_t)p->weight[3][32 + ch] * (int64_t)g[ch];
    }
    if (z0 < (int64_t)INT32_MIN || z0 > (int64_t)INT32_MAX || z1 < (int64_t)INT32_MIN || z1 > (int64_t)INT32_MAX) {
        die("a fully connected logit left int32");
    }
    *score = (int32_t)sat_signed(z1 - z0, 32);
}

static void mismatch(const char *what, int window, int index, int64_t expected, int64_t actual) {
    fprintf(stderr, "mismatch %s window %d index %d: expected %lld actual %lld\n", what, window, index, (long long)expected, (long long)actual);
    g_failures += 1;
}

static int run_set(const char *dir) {
    char path[512];
    Profile profile;
    int16_t *input;
    uint32_t *flags;
    uint32_t *exp_score;
    size_t n_flags = 0;
    size_t n_score = 0;
    int n_windows;
    int w;
    int ch;
    int t;
    int64_t state[MAX_CH][3][2];
    int32_t conv[3][MAX_COUT * MAX_T];
    int conv_len[3];
    uint8_t g[32];
    FILE *y16_fp;
    FILE *x8_fp;
    FILE *layers_fp;

    memset(&profile, 0, sizeof profile);
    memset(state, 0, sizeof state);
    snprintf(path, sizeof path, "%s/profile.bin", dir);
    load_profile(path, &profile);

    snprintf(path, sizeof path, "%s/flags.bin", dir);
    flags = read_u32_file(path, &n_flags);
    n_windows = (int)n_flags;
    snprintf(path, sizeof path, "%s/input.bin", dir);
    input = read_i16_windows(path, n_windows, profile.n_channels);
    snprintf(path, sizeof path, "%s/expected_score.bin", dir);
    exp_score = read_u32_file(path, &n_score);
    if (n_score != (size_t)n_windows) {
        die("expected_score.bin does not have one word per window");
    }

    snprintf(path, sizeof path, "%s/expected_y16.bin", dir);
    y16_fp = fopen(path, "rb");
    snprintf(path, sizeof path, "%s/expected_x8.bin", dir);
    x8_fp = fopen(path, "rb");
    snprintf(path, sizeof path, "%s/expected_layers.bin", dir);
    layers_fp = fopen(path, "rb");
    if (y16_fp == NULL || x8_fp == NULL || layers_fp == NULL) {
        die("cannot open an expected file");
    }

    for (w = 0; w < n_windows; w++) {
        int16_t raw[MAX_CH][WIN];
        int16_t y16[MAX_CH][WIN];
        int8_t x8[MAX_CH][WIN];
        int32_t score = 0;
        const int16_t *win = input + (size_t)w * (size_t)profile.n_channels * (size_t)WIN;

        if (flags[w] & 1u) {
            memset(state, 0, sizeof state);
        }
        for (t = 0; t < WIN; t++) {
            for (ch = 0; ch < profile.n_channels; ch++) {
                raw[ch][t] = win[t * profile.n_channels + ch];
            }
        }
        if (flags[w] & 2u) {
            for (ch = 0; ch < profile.n_channels; ch++) {
                memcpy(y16[ch], raw[ch], sizeof y16[ch]);
            }
        } else {
            for (ch = 0; ch < profile.n_channels; ch++) {
                filter_channel(&profile, raw[ch], state[ch], y16[ch]);
            }
        }
        for (ch = 0; ch < profile.n_channels; ch++) {
            for (t = 0; t < WIN; t++) {
                x8[ch][t] = to_x8(y16[ch][t], profile.input_shift);
            }
        }
        /* expected_y16 and expected_x8 are time-major, channel-minor (H3). */
        for (t = 0; t < WIN; t++) {
            for (ch = 0; ch < profile.n_channels; ch++) {
                unsigned char exp_y[2];
                unsigned char exp_x;
                int16_t ey;
                if (fread(exp_y, 1, 2, y16_fp) != 2) {
                    die("expected_y16.bin ended early");
                }
                ey = (int16_t)((uint16_t)exp_y[0] | ((uint16_t)exp_y[1] << 8));
                if (ey != y16[ch][t] && g_failures < 8) {
                    mismatch("y16", w, t * profile.n_channels + ch, ey, y16[ch][t]);
                } else if (ey != y16[ch][t]) {
                    g_failures += 1;
                }
                if (fread(&exp_x, 1, 1, x8_fp) != 1) {
                    die("expected_x8.bin ended early");
                }
                if ((int8_t)exp_x != x8[ch][t] && g_failures < 8) {
                    mismatch("x8", w, t * profile.n_channels + ch, (int8_t)exp_x, x8[ch][t]);
                } else if ((int8_t)exp_x != x8[ch][t]) {
                    g_failures += 1;
                }
            }
        }
        infer_window(&profile, x8, conv, conv_len, g, &score);
        if (as_i32(exp_score[w]) != score && g_failures < 8) {
            mismatch("score", w, 0, as_i32(exp_score[w]), score);
        } else if (as_i32(exp_score[w]) != score) {
            g_failures += 1;
        }
        for (ch = 0; ch < 3; ch++) {
            int count = profile.layers[ch].out_ch * conv_len[ch];
            int i;
            for (i = 0; i < count; i++) {
                unsigned char exp_a;
                if (fread(&exp_a, 1, 1, layers_fp) != 1) {
                    die("expected_layers.bin ended early");
                }
                if ((int)exp_a != conv[ch][i] && g_failures < 8) {
                    mismatch(ch == 0 ? "conv1" : ch == 1 ? "conv2" : "conv3", w, i, exp_a, conv[ch][i]);
                } else if ((int)exp_a != conv[ch][i]) {
                    g_failures += 1;
                }
            }
            /* Each tensor starts on a new word, so 0 to 3 padding bytes follow. */
            {
                int pad = (4 - (count % 4)) % 4;
                int i_pad;
                for (i_pad = 0; i_pad < pad; i_pad++) {
                    unsigned char z;
                    if (fread(&z, 1, 1, layers_fp) != 1 || z != 0) {
                        die("expected_layers.bin padding is not zero");
                    }
                }
            }
        }
        for (ch = 0; ch < 32; ch++) {
            unsigned char exp_g;
            if (fread(&exp_g, 1, 1, layers_fp) != 1) {
                die("expected_layers.bin ended during g");
            }
            if (exp_g != g[ch] && g_failures < 8) {
                mismatch("g", w, ch, exp_g, g[ch]);
            } else if (exp_g != g[ch]) {
                g_failures += 1;
            }
        }
    }
    if (fgetc(y16_fp) != EOF || fgetc(x8_fp) != EOF || fgetc(layers_fp) != EOF) {
        die("an expected file has bytes left over");
    }
    fclose(y16_fp);
    fclose(x8_fp);
    fclose(layers_fp);
    free(input);
    free(flags);
    free(exp_score);
    if (g_failures != 0) {
        fprintf(stderr, "cnn_int: %d mismatches in %s\n", g_failures, dir);
        return 1;
    }
    printf("cnn_int: %s exact (%d windows, %d channels, arch %d, profile %u)\n", dir, n_windows, profile.n_channels, profile.arch_id, profile.profile_id);
    return 0;
}

int main(int argc, char **argv) {
    int i;
    int rc = 0;
    check_rounding();
    if (argc < 2) {
        fprintf(stderr, "usage: cnn_int <vector-set-dir>...\n");
        return 2;
    }
    for (i = 1; i < argc; i++) {
        g_failures = 0;
        rc |= run_set(argv[i]);
    }
    return rc;
}
