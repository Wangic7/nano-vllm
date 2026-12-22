// Paged single-token GQA decode. Compiled with NVRTC, no CUDA SDK headers.
// A CTA owns one (request, Q head or pair, KV split). 16 half-warps independently
// stream attention states, so neither logits nor probabilities go to DRAM.
namespace {
constexpr int D = 128;
constexpr int PAGE = 256;
constexpr int LANES = 16;
constexpr int VEC = D / LANES;
constexpr int GROUPS = 16;
constexpr int STATE = D + 2;  // max, sum of exponentials, unnormalized values

struct __align__(16) Pack {
    unsigned short v[VEC];
};

__device__ __forceinline__ float unpack(unsigned short x) {
#if USE_BF16
    return __uint_as_float(unsigned(x) << 16);
#else
    float y;
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x));
    return y;
#endif
}

__device__ __forceinline__ unsigned short pack(float x) {
    unsigned short y;
#if USE_BF16
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
#else
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x));
#endif
    return y;
}

// Merge FP32 states in a shared exponential frame. Empty ranges contribute
// neither mass nor values. Avoid exp(-inf - -inf) for zero-length graph rows.
__device__ __forceinline__ void merge(
    const float *states, int count, float *partial, unsigned short *out, int i
) {
    if (i >= D) return;
    float largest = -__int_as_float(0x7f800000);
    for (int s = 0; s < count; ++s)
        largest = fmaxf(largest, states[s * STATE]);
    float den = 0.f, num = 0.f;
    for (int s = 0; s < count; ++s) {
        const float *p = states + s * STATE;
        float factor = p[1] == 0.f ? 0.f : __expf(p[0] - largest);
        den += factor * p[1];
        num += factor * p[2 + i];
    }
    if (partial) {
        if (i == 0) {
            partial[0] = largest;
            partial[1] = den;
        }
        partial[2 + i] = num;
    } else {
        // Each half-warp stored registers by component, transpose on output.
        out[(i % LANES) * VEC + i / LANES] = pack(den == 0.f ? 0.f : num / den);
    }
}
template<int Q>
__device__ __forceinline__ void decode(
    const Pack *__restrict__ q, const Pack *__restrict__ k, const Pack *__restrict__ v,
    const int *lens, const int *pages, unsigned short *out, float *workspace,
    int heads, int kv_heads, int num_blocks, int width, float scale
) {
    __shared__ float states[Q][GROUPS * STATE];
    const int row = blockIdx.x * Q, split = blockIdx.y, splits = gridDim.y;
    const int b = row / heads, kv_head = (row % heads) / (heads / kv_heads);
    const int lane = threadIdx.x % LANES, group = threadIdx.x / LANES;
    const int n = lens[b];
    const bool valid = n >= 0 && n <= (long long)width * PAGE;
    const int start = valid ? (long long)n * split / splits : 0;
    const int end = valid ? (long long)n * (split + 1) / splits : 0;

    const float nan = __int_as_float(0x7fc00000);
    float m[Q], sum[Q], query[Q][VEC], acc[Q][VEC] = {};
    #pragma unroll
    for (int h = 0; h < Q; ++h) {
        m[h] = -__int_as_float(0x7f800000);
        sum[h] = valid ? 0.f : nan;
        const Pack vec = q[(long long)(row + h) * LANES + lane];
        #pragma unroll
        for (int j = 0; j < VEC; ++j) query[h][j] = unpack(vec.v[j]);
    }

    for (long long pos = (long long)start + group; pos < end; pos += GROUPS) {
        const int page = pages[(long long)b * width + pos / PAGE];
        if ((unsigned)page >= (unsigned)num_blocks) {
            // Invalid active entries poison this row without an out-of-range read.
            #pragma unroll
            for (int h = 0; h < Q; ++h) sum[h] = nan;
            break;
        }
        const long long token = (long long)page * PAGE + pos % PAGE;
        const long long offset = (token * kv_heads + kv_head) * LANES + lane;
        // Q=2 is legal only within one KV group. Reuse the same two
        // 16-byte loads, but never share a logit or a softmax denominator.
        const Pack key = k[offset], val = v[offset];
        const unsigned mask = (threadIdx.x & LANES) ? 0xffff0000u : 0x0000ffffu;
        #pragma unroll
        for (int h = 0; h < Q; ++h) {
            float dot = 0.f;
            #pragma unroll
            for (int j = 0; j < VEC; ++j) dot += query[h][j] * unpack(key.v[j]);
            #pragma unroll
            for (int d = LANES / 2; d > 0; d /= 2)
                dot += __shfl_xor_sync(mask, dot, d, LANES);

            const float score = dot * scale;
            const float next = fmaxf(m[h], score);
            const float old = __expf(m[h] - next), weight = __expf(score - next);
            sum[h] = sum[h] * old + weight;
            #pragma unroll
            for (int j = 0; j < VEC; ++j)
                acc[h][j] = acc[h][j] * old + weight * unpack(val.v[j]);
            m[h] = next;
        }
    }
    #pragma unroll
    for (int h = 0; h < Q; ++h) {
        float *state = states[h] + group * STATE;
        if (lane == 0) {
            state[0] = m[h];
            state[1] = sum[h];
        }
        #pragma unroll
        for (int j = 0; j < VEC; ++j) state[2 + j * LANES + lane] = acc[h][j];
    }
    __syncthreads();
    // Each 128-thread half of the CTA can merge a different query head.
    const int h = Q == 1 ? 0 : threadIdx.x / D;
    const long long out_row = row + h;
    float *part = splits == 1 ? nullptr : workspace + (out_row * splits + split) * STATE;
    merge(states[h], GROUPS, part, out + out_row * D, threadIdx.x - h * D);
}
} // namespace

extern "C" __global__ void paged_gqa(
    const Pack *__restrict__ q, const Pack *__restrict__ k, const Pack *__restrict__ v,
    const int *lens, const int *pages, unsigned short *out, float *workspace,
    int heads, int kv_heads, int num_blocks, int width, float scale
) {
    decode<1>(q, k, v, lens, pages, out, workspace, heads, kv_heads, num_blocks, width, scale);
}

extern "C" __global__ void paged_gqa_pair(
    const Pack *__restrict__ q, const Pack *__restrict__ k, const Pack *__restrict__ v,
    const int *lens, const int *pages, unsigned short *out, float *workspace,
    int heads, int kv_heads, int num_blocks, int width, float scale
) {
    decode<2>(q, k, v, lens, pages, out, workspace, heads, kv_heads, num_blocks, width, scale);
}

extern "C" __global__ void merge_splits(const float *workspace, unsigned short *out, int splits) {
    const long long row = blockIdx.x;
    merge(workspace + row * splits * STATE, splits, nullptr, out + row * D, threadIdx.x);
}
