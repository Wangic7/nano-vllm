// Paged single-token GQA decode. Compiled with NVRTC, no CUDA SDK headers.
// A CTA owns one (request, query head, KV split). 16 half-warps independently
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
    const float *states, int count, float *partial, unsigned short *out
) {
    const int i = threadIdx.x;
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
} // namespace

extern "C" __global__ void paged_gqa(
    const Pack *__restrict__ q, const Pack *__restrict__ k, const Pack *__restrict__ v,
    const int *lens, const int *pages, unsigned short *out, float *workspace,
    int heads, int kv_heads, int num_blocks, int width, float scale
) {
    __shared__ float states[GROUPS * STATE];
    const int row = blockIdx.x, split = blockIdx.y, splits = gridDim.y;
    const int b = row / heads, kv_head = (row % heads) / (heads / kv_heads);
    const int lane = threadIdx.x % LANES, group = threadIdx.x / LANES;
    const int n = lens[b];
    const bool valid = n >= 0 && n <= (long long)width * PAGE;
    const int start = valid ? (long long)n * split / splits : 0;
    const int end = valid ? (long long)n * (split + 1) / splits : 0;

    const float nan = __int_as_float(0x7fc00000);
    float m = -__int_as_float(0x7f800000);
    float sum = valid ? 0.f : nan;
    float query[VEC], acc[VEC] = {};
    const Pack query_vec = q[(long long)row * LANES + lane];
    #pragma unroll
    for (int j = 0; j < VEC; ++j) query[j] = unpack(query_vec.v[j]);

    for (long long pos = (long long)start + group; pos < end; pos += GROUPS) {
        const int page = pages[(long long)b * width + pos / PAGE];
        if ((unsigned)page >= (unsigned)num_blocks) {
            // Invalid active entries poison this row without an out-of-range read.
            sum = nan;
            break;
        }
        const long long token = (long long)page * PAGE + pos % PAGE;
        const long long offset = (token * kv_heads + kv_head) * LANES + lane;
        const Pack key = k[offset], val = v[offset];
        float dot = 0.f;
        #pragma unroll
        for (int j = 0; j < VEC; ++j) dot += query[j] * unpack(key.v[j]);
        const unsigned mask = (threadIdx.x & LANES) ? 0xffff0000u : 0x0000ffffu;
        #pragma unroll
        for (int d = LANES / 2; d > 0; d /= 2)
            dot += __shfl_xor_sync(mask, dot, d, LANES);

        const float score = dot * scale;
        const float next = fmaxf(m, score);
        const float old = __expf(m - next), weight = __expf(score - next);
        sum = sum * old + weight;
        #pragma unroll
        for (int j = 0; j < VEC; ++j)
            acc[j] = acc[j] * old + weight * unpack(val.v[j]);
        m = next;
    }
    float *state = states + group * STATE;
    if (lane == 0) {
        state[0] = m;
        state[1] = sum;
    }
    #pragma unroll
    for (int j = 0; j < VEC; ++j) state[2 + j * LANES + lane] = acc[j];
    __syncthreads();
    float *part = splits == 1 ? nullptr : workspace + ((long long)row * splits + split) * STATE;
    merge(states, GROUPS, part, out + (long long)row * D);
}

extern "C" __global__ void merge_splits(const float *workspace, unsigned short *out, int splits) {
    const long long row = blockIdx.x;
    merge(workspace + row * splits * STATE, splits, nullptr, out + row * D);
}
