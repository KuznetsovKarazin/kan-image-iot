#include "vww_core.h"
#include <math.h>
#include <new>

// H3-MLP seed 42. Layer order and checkpoint convention follow VWW-KOS-01
// by Vitalii Kosolapov. All neural-network operations are scalar FP32.
namespace {
struct Affine { const float *w, *a, *b; };
struct Dense { const float *w, *b; };
struct Block {
    int in, out;
    Affine expand, depth;
    Dense reduce, excite;
    Affine project;
};
#include "vww_weights.h"

struct Buffer {
    float image[32 * 32 * 24];    // after stages.1; later blocks overwrite in place
    float ring0[3 * 64 * 32];
    float ring1[3 * 64 * 32];
    float residual[2 * 64 * 16];  // stem rows for the first residual connection
    float gain0[128], gain1[32];
    float tmp[128], squeeze[32], residual_pixel[16];
};
static_assert(sizeof(float) == 4, "Requires 32-bit float");
static_assert(sizeof(Buffer) <= VWW_WORKSPACE_BYTES, "Workspace too small");

inline float sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
inline float silu(float v) { return v * sigmoid(v); }

inline float dot(const float *w, const float *x, int n) {
    float y = 0.0f;
    for (int i = 0; i < n; ++i) y += w[i] * x[i];
    return y;
}

inline void expand_at(const Block &b, const float *x, float *e) {
    for (int k = 0; k < b.in * 2; ++k)
        e[k] = silu(dot(b.expand.w + k * b.in, x, b.in) * b.expand.a[k] + b.expand.b[k]);
}

inline void project_at(const Block &b, const float *x, const float *skip, float *o) {
    const int d = 2 * b.in;
    for (int k = 0; k < b.out; ++k) {
        float v = dot(b.project.w + k * d, x, d) * b.project.a[k] + b.project.b[k];
        o[k] = skip ? v + skip[k] : v;
    }
}

void excite(const Block &b, int size, float *sum, float *small) {
    const int d = 2 * b.in;
    const int h = d / 4;
    for (int k = 0; k < d; ++k) sum[k] /= float(size * size);
    for (int k = 0; k < h; ++k)
        small[k] = silu(dot(b.reduce.w + k * d, sum, d) + b.reduce.b[k]);
    for (int k = 0; k < d; ++k)
        sum[k] = sigmoid(dot(b.excite.w + k * h, small, h) + b.excite.b[k]);
}

// ring contains expanded rows in slots y % 3. Coordinates refer to input
// pixels. Padded values are zero in feature space, after the expand stage.
inline void depth_at(const Block &b, const float *ring, int size,
                     int y, int x, float *out) {
    const int d = 2 * b.in;
    const float *p[9];
    const int pitch = size * d;
    for (int j = 0; j < 3; ++j) {
        const int row = y + j - 1;
        const float *center = (row >= 0 && row < size) ?
            ring + (row % 3) * pitch + x * d : nullptr;
        p[3*j] = center && x ? center - d : nullptr;
        p[3*j+1] = center;
        p[3*j+2] = center && x+1 < size ? center + d : nullptr;
    }
    for (int k = 0; k < d; ++k) {
        const float *w = b.depth.w + k * 9;
        float sum = 0.f;
        for (int i = 0; i < 9; ++i)
            if (p[i]) sum += p[i][k] * w[i];
        out[k] = silu(sum * b.depth.a[k] + b.depth.b[k]);
    }
}

inline void stem_at(const uint8_t *rgb, bool reflect, int y, int x, float *out) {
    float patch[27];
    for (int j = 0; j < 3; ++j) {
        const int row = 2 * y + j - 1;
        for (int i = 0; i < 3; ++i) {
            const int col = 2 * x + i - 1;
            const uint8_t *q = (row >= 0 && col >= 0) ?
                rgb + 3 * (128 * row + (reflect ? 127-col : col)) : nullptr;
            for (int c = 0; c < 3; ++c)
                patch[c*9 + j*3 + i] = q ? rgb_table[256*c + q[c]] : 0.0f;
        }
    }
    for (int k = 0; k < 16; ++k)
        out[k] = silu(dot(stem.w + k * 27, patch, 27) * stem.a[k] + stem.b[k]);
}

// One sweep determines the stage-0 channel gains, another determines the
// stage-1 gains, and the third produces the compact [32,32,24] feature map.
// Recomputing the first rows removes the need to retain two full 64x64 maps.
void initial(const uint8_t *rgb, bool reflect, Buffer &a, VwwProgress progress) {
    const Block &b0 = blocks[0], &b1 = blocks[1];
    for (int k = 0; k < 32; ++k) a.gain0[k] = a.gain1[k] = 0.0f;
    for (int pass = 0; pass < 3; ++pass) {
        for (int row = 0; row <= 64; ++row) {
            if (row < 64) {
                for (int x = 0; x < 64; ++x) {
                    float *s = a.residual + ((row % 2)*64 + x)*16;
                    stem_at(rgb, reflect, row, x, s);
                    expand_at(b0, s, a.ring0 + ((row % 3)*64 + x)*32);
                }
            }
            const int y = row - 1;
            if (y < 0) continue;
            for (int x = 0; x < 64; ++x) {
                depth_at(b0, a.ring0, 64, y, x, a.tmp);
                if (pass == 0) {
                    for (int k = 0; k < 32; ++k) a.gain0[k] += a.tmp[k];
                } else {
                    for (int k = 0; k < 32; ++k) a.tmp[k] *= a.gain0[k];
                    const float *s = a.residual + ((y % 2)*64 + x)*16;
                    project_at(b0, a.tmp, s, a.residual_pixel);
                    expand_at(b1, a.residual_pixel, a.ring1 + ((y % 3)*64 + x)*32);
                }
            }
            if (pass != 0 && (y % 2 == 1)) {
                for (int x = 0; x < 64; x+=2) {
                    depth_at(b1, a.ring1, 64, y-1, x, a.tmp);
                    if (pass == 1) {
                        for (int k = 0; k < 32; ++k) a.gain1[k] += a.tmp[k];
                    } else {
                        for (int k = 0; k < 32; ++k) a.tmp[k] *= a.gain1[k];
                        project_at(b1, a.tmp, nullptr, a.image + ((y/2)*32 + x/2)*24);
                    }
                }
            }
            if (progress && (y % 8 == 7)) progress();
        }
        if (pass == 0) excite(b0, 64, a.gain0, a.squeeze);
        if (pass == 1) excite(b1, 32, a.gain1, a.squeeze);
    }
}

// Expanded rows are computed before overwriting a source row. Block outputs
// never need more space per row than their inputs (stride 1 or 2).
int later(const Block &b, int size, Buffer &a, VwwProgress progress) {
    const int d = 2 * b.in;
    const bool skip = b.in == b.out;
    const int stride = skip ? 1 : 2;
    const int outsize = size / stride;
    for (int k = 0; k < d; ++k) a.gain0[k] = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        for (int row = 0; row <= size; ++row) {
            if (row < size) {
                for (int x = 0; x < size; ++x)
                    expand_at(b, a.image + (row*size + x)*b.in,
                              a.ring0 + ((row%3)*size + x)*d);
            }
            const int y = row - 1;
            if (y < 0 || y % stride != 0) continue;
            for (int x = 0; x < size; x+=stride) {
                depth_at(b, a.ring0, size, y, x, a.tmp);
                if (pass == 0) {
                    for (int k = 0; k < d; ++k) a.gain0[k] += a.tmp[k];
                } else {
                    for (int k = 0; k < d; ++k) a.tmp[k] *= a.gain0[k];
                    float *o = a.image + ((y/stride)*outsize + x/stride)*b.out;
                    project_at(b, a.tmp, skip ? o : nullptr, o);
                }
            }
        }
        if (pass == 0) excite(b, outsize, a.gain0, a.squeeze);
        if (progress) progress();
    }
    return outsize;
}

float classify(Buffer &a, int size) {
    const int n = size * size;
    float *pool = a.ring0, *vec = pool+192, *h = vec+64;
    for (int k=0; k < 96; ++k) {
        float sum = 0.f, peak = a.image[k];
        for (int i=0; i < n; ++i) {
            const float v = a.image[96*i+k];
            sum += v;
            if (v>peak) peak = v;
        }
        pool[k] = sum/n;
        pool[96+k] = peak;
    }
    for (int k=0; k < 64; ++k)
        vec[k] = tanhf(dot(projection.w + k*192, pool, 192) *
                         projection.a[k] + projection.b[k]);
    for (int k=0; k < 267; ++k)
        h[k] = silu(dot(hidden.w + k*64, vec, 64) + hidden.b[k]);
    const float z0 = dot(output.w, h, 267) + output.b[0];
    const float z1 = dot(output.w+267, h, 267) + output.b[1];
    return sigmoid(z1-z0);
}
} // namespace

float vww_predict(const uint8_t* rgb, bool reflect, void* workspace, VwwProgress progress) {
    if (!rgb || !workspace || (reinterpret_cast<uintptr_t>(workspace) % alignof(Buffer)) != 0)
        return NAN;
    Buffer &a = *new (workspace) Buffer;
    initial(rgb,reflect,a,progress);
    int size = 32;
    for (int i=2; i<7; ++i) size = later(blocks[i], size, a, progress);
    return classify(a,size);
}
