// Fused scoring and selection.
//
// A plain implementation scores B x N into memory and then selects from that matrix, which costs 4*B*N bytes and a
// second pass over every score. Here scores never leave the registers unless they can still be in the top K:
//
//   1. Items are shuffled once at build time, so any prefix is a uniform random sample.
//   2. Each user is scored against that prefix. The sample quantile gives a threshold that should let a few times K
//      items through.
//   3. The full pass scores everything with a blocked matrix multiply (4x4 register tiles fed from shared memory) and
//      appends only keys above the threshold to a small per-user buffer.
//   4. Each buffer is sorted in shared memory. If fewer than K keys passed, or the buffer overflowed, the threshold is
//      corrected and that user runs again, so the result is always exact.
//
// Keys are 64 bits: order-preserving score bits, then the inverted item index.
#include "topk.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_OK(x)                                                                                      \
    do {                                                                                                \
        cudaError_t e_ = (x);                                                                           \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x ": ") + cudaGetErrorString(e_)); \
    } while (0)

constexpr int UT = 64;            // users per block
constexpr int IT = 32;            // items per tile
constexpr int THREADS = UT / 4 * (IT / 4);
constexpr int CAP = 4096;         // candidate buffer per user, power of two
constexpr int SAMPLE_TILES = CAP / IT;
constexpr int SAMPLE_KEEP = 1024; // sorted sample keys kept per user
constexpr int SHARED_LIMIT = 48 * 1024;

__device__ __forceinline__ uint64_t make_key(float s, int32_t idx) {
    uint32_t b = __float_as_uint(s + 0.0f);  // -0 becomes +0
    b ^= (uint32_t)((int32_t)b >> 31) | 0x80000000u;
    return ((uint64_t)b << 32) | (uint32_t)~idx;
}
__device__ __forceinline__ float key_score(uint64_t k) {
    uint32_t b = (uint32_t)(k >> 32);
    b ^= ((b >> 31) - 1u) | 0x80000000u;
    return __uint_as_float(b);
}
__device__ __forceinline__ int32_t key_index(uint64_t k) { return (int32_t)~(uint32_t)k; }

// Row-major users -> [tile][dim][slot], picking the rows listed in `rows`.
__global__ void pack_users(const float* in, const int32_t* rows, int n, int d, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pad = (n + UT - 1) / UT * UT;
    if (i >= n_pad * d) return;
    int tile = i / (UT * d), rest = i - tile * UT * d;
    int dim = rest / UT, u = tile * UT + rest % UT;
    out[i] = u < n ? in[(size_t)rows[u] * d + dim] : 0.0f;
}

// One block handles UT users against `n_tiles` item tiles starting at blockIdx.y * n_tiles.
// Thread (ug, ig) owns users 4*ug..4*ug+3 and item slots 4*ig..4*ig+3 of the current tile.
__global__ void score_filter(const float4* users, const float4* items, const int32_t* perm, int n_users, int n_items,
                             int d, int tiles_per_block, int total_tiles, const uint64_t* theta, uint32_t* count,
                             uint64_t* cand) {
    extern __shared__ float4 smem[];
    float4* su = smem;                 // [d][UT/4]
    float4* si = smem + d * (UT / 4);  // [d][IT/4]
    const int t = threadIdx.x, ug = t % (UT / 4), ig = t / (UT / 4);
    const float4* ublock = users + (size_t)blockIdx.x * d * (UT / 4);
    for (int i = t; i < d * (UT / 4); i += THREADS) su[i] = ublock[i];

    const int u0 = blockIdx.x * UT + ug * 4;
    uint64_t th[4];
    float ths[4];
    for (int a = 0; a < 4; a++) {
        th[a] = u0 + a < n_users ? theta[u0 + a] : ~0ull;
        ths[a] = u0 + a < n_users ? (th[a] ? key_score(th[a]) : __uint_as_float(0xff800000u))
                              : __uint_as_float(0x7f800000u);  // no threshold, or an empty user slot
    }

    const int first = blockIdx.y * tiles_per_block, last = min(first + tiles_per_block, total_tiles);
    for (int tile = first; tile < last; tile++) {
        const float4* src = items + (size_t)tile * d * (IT / 4);
        __syncthreads();
        for (int i = t; i < d * (IT / 4); i += THREADS) si[i] = src[i];
        __syncthreads();

        float acc[4][4] = {};
        const float4 *pu = su + ug, *pi = si + ig;
        for (int k = 0; k < d; k++, pu += UT / 4, pi += IT / 4) {
            const float4 a = *pu, b = *pi;
            acc[0][0] = fmaf(a.x, b.x, acc[0][0]); acc[0][1] = fmaf(a.x, b.y, acc[0][1]);
            acc[0][2] = fmaf(a.x, b.z, acc[0][2]); acc[0][3] = fmaf(a.x, b.w, acc[0][3]);
            acc[1][0] = fmaf(a.y, b.x, acc[1][0]); acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
            acc[1][2] = fmaf(a.y, b.z, acc[1][2]); acc[1][3] = fmaf(a.y, b.w, acc[1][3]);
            acc[2][0] = fmaf(a.z, b.x, acc[2][0]); acc[2][1] = fmaf(a.z, b.y, acc[2][1]);
            acc[2][2] = fmaf(a.z, b.z, acc[2][2]); acc[2][3] = fmaf(a.z, b.w, acc[2][3]);
            acc[3][0] = fmaf(a.w, b.x, acc[3][0]); acc[3][1] = fmaf(a.w, b.y, acc[3][1]);
            acc[3][2] = fmaf(a.w, b.z, acc[3][2]); acc[3][3] = fmaf(a.w, b.w, acc[3][3]);
        }
        const int base = tile * IT + ig * 4;
#pragma unroll
        for (int a = 0; a < 4; a++) {
#pragma unroll
            for (int b = 0; b < 4; b++) {
                if (acc[a][b] >= ths[a] && base + b < n_items) {
                    uint64_t key = make_key(acc[a][b], perm[base + b]);
                    if (key >= th[a] && u0 + a < n_users) {
                        uint32_t p = atomicAdd(&count[u0 + a], 1u);
                        if (p < CAP) cand[(size_t)(u0 + a) * CAP + p] = key;
                    }
                }
            }
        }
    }
}

// Sort each user's buffer, largest key first, with a bitonic network in shared memory.
constexpr int SORT_THREADS = 256;
__global__ void sort_candidates(const uint32_t* count, uint64_t* cand, int n_users, int keep) {
    extern __shared__ uint64_t s[];
    const int u = blockIdx.x, t = threadIdx.x;
    if (u >= n_users) return;
    uint64_t* c = cand + (size_t)u * CAP;
    const int n = min(count[u], (uint32_t)CAP);
    int size = SORT_THREADS;
    while (size < n) size <<= 1;
    for (int i = t; i < size; i += SORT_THREADS) s[i] = i < n ? c[i] : 0ull;
    for (int width = 2; width <= size; width <<= 1) {
        for (int step = width >> 1; step > 0; step >>= 1) {
            __syncthreads();
            for (int j = t; j < size / 2; j += SORT_THREADS) {
                int lo = (j / step) * step * 2 + j % step;  // j-th pair at this distance
                int hi = lo + step;
                bool desc = ((lo / width) & 1) == 0;
                uint64_t x = s[lo], y = s[hi];
                if ((x < y) == desc) { s[lo] = y; s[hi] = x; }
            }
        }
    }
    __syncthreads();
    for (int i = t; i < min(size, keep); i += SORT_THREADS) c[i] = s[i];
}

__global__ void copy_sample(const uint64_t* cand, uint64_t* sample, int n_users) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_users * SAMPLE_KEEP) return;
    sample[i] = cand[(size_t)(i / SAMPLE_KEEP) * CAP + i % SAMPLE_KEEP];
}

__global__ void emit(const uint64_t* cand, const int32_t* rows, const uint32_t* count, int n_users, int k, int32_t* idx,
                     float* score) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_users * k) return;
    int u = i / k, r = i % k;
    if (count[u] < (uint32_t)k || count[u] > CAP) return;  // this user will be retried
    uint64_t key = cand[(size_t)u * CAP + r];
    idx[(size_t)rows[u] * k + r] = key_index(key);
    score[(size_t)rows[u] * k + r] = key_score(key);
}

void* TopKIndex::alloc(size_t b) {
    void* p;
    CUDA_OK(cudaMalloc(&p, b));
    bytes_ += b;
    return p;
}

TopKIndex::TopKIndex(const float* items, int n, int d, int max_batch)
    : n_(n), d_(d), tiles_((n + IT - 1) / IT), max_batch_((max_batch + UT - 1) / UT * UT) {
    if (n <= 0 || d <= 0 || max_batch <= 0) throw std::invalid_argument("sizes must be positive");
    if ((size_t)d * (UT + IT) * sizeof(float) > SHARED_LIMIT) throw std::invalid_argument("dim must be at most 128");
    std::vector<int32_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), std::mt19937(12345));
    std::vector<float> packed((size_t)tiles_ * d * IT, 0.0f);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < d; k++) packed[((size_t)(i / IT) * d + k) * IT + i % IT] = items[(size_t)perm[i] * d + k];
    items_ = (float*)alloc(packed.size() * sizeof(float));
    perm_ = (int32_t*)alloc((size_t)n * sizeof(int32_t));
    users_raw_ = (float*)alloc((size_t)max_batch_ * d * sizeof(float));
    users_ = (float*)alloc((size_t)max_batch_ * d * sizeof(float));
    rows_ = (int32_t*)alloc((size_t)max_batch_ * sizeof(int32_t));
    count_ = (uint32_t*)alloc((size_t)max_batch_ * sizeof(uint32_t));
    theta_ = (uint64_t*)alloc((size_t)max_batch_ * sizeof(uint64_t));
    cand_ = (uint64_t*)alloc((size_t)max_batch_ * CAP * sizeof(uint64_t));
    sample_ = (float*)alloc((size_t)max_batch_ * SAMPLE_KEEP * sizeof(uint64_t));
    CUDA_OK(cudaMemcpy(items_, packed.data(), packed.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(perm_, perm.data(), (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice));
}

TopKIndex::~TopKIndex() {
    for (void* p : {(void*)items_, (void*)perm_, (void*)users_raw_, (void*)users_, (void*)rows_, (void*)count_,
                    (void*)theta_, (void*)cand_, (void*)sample_, (void*)out_idx_, (void*)out_score_})
        if (p) cudaFree(p);
}

TopKStats TopKIndex::search(const float* users, int n_total, int k, int32_t* out_idx, float* out_score, bool dev) {
    if (k <= 0 || k > n_ || k > CAP / 4) throw std::invalid_argument("k must be in 1..min(n_items, 1024)");
    TopKStats stats;
    using Clock = std::chrono::steady_clock;
    if (profile) CUDA_OK(cudaDeviceSynchronize());
    auto last = Clock::now();
    auto mark = [&](double& stage) {  // add the time since the previous mark to this stage
        if (!profile) return;
        CUDA_OK(cudaDeviceSynchronize());
        auto now = Clock::now();
        stage += std::chrono::duration<double, std::milli>(now - last).count();
        last = now;
    };
    const size_t smem = (size_t)d_ * (UT + IT) * sizeof(float);
    const bool sampled = n_ > CAP;  // a small catalog fits in the buffers, so nothing needs filtering
    const int n_sample = std::min(n_, SAMPLE_TILES * IT);
    // Aim for this many keys per user: far enough above k that sampling noise rarely undershoots, and below CAP / 2.
    const double frac = (double)n_sample / n_;
    int rank0 = 0;
    if (sampled) {
        double r = k * frac;
        r = r + 5 * std::sqrt(r + 1) + 3;
        rank0 = (int)std::min({std::ceil(r), CAP * 0.6 * frac, (double)SAMPLE_KEEP - 1});
        rank0 = std::max(rank0, 1);
    }
    if (!dev) {
        if (out_idx_) { cudaFree(out_idx_); cudaFree(out_score_); out_idx_ = nullptr; out_score_ = nullptr; }
        CUDA_OK(cudaMalloc((void**)&out_idx_, (size_t)max_batch_ * k * sizeof(int32_t)));
        CUDA_OK(cudaMalloc((void**)&out_score_, (size_t)max_batch_ * k * sizeof(float)));
    }
    auto pass = [&](int n, int tiles, int n_items, int keep, double& score_stage, double& sort_stage) {
        CUDA_OK(cudaMemset(count_, 0, (size_t)n * sizeof(uint32_t)));
        const int ub = (n + UT - 1) / UT;
        const int per_block = std::max(1, std::min(256, (tiles + 63) / 64));
        const int ib = (tiles + per_block - 1) / per_block;
        score_filter<<<dim3(ub, ib), THREADS, smem>>>((const float4*)users_, (const float4*)items_, perm_, n, n_items, d_,
                                                      per_block, tiles, theta_, count_, cand_);
        mark(score_stage);
        sort_candidates<<<n, SORT_THREADS, CAP * sizeof(uint64_t)>>>(count_, cand_, n, keep);
        CUDA_OK(cudaGetLastError());
        mark(sort_stage);
    };
    for (int begin = 0; begin < n_total; begin += max_batch_) {
        const int n = std::min(max_batch_, n_total - begin);
        const float* src = users + (size_t)begin * d_;
        if (!dev) {
            CUDA_OK(cudaMemcpy(users_raw_, src, (size_t)n * d_ * sizeof(float), cudaMemcpyHostToDevice));
            src = users_raw_;
        }
        int32_t* idx = dev ? out_idx + (size_t)begin * k : out_idx_;
        float* score = dev ? out_score + (size_t)begin * k : out_score_;
        std::vector<int32_t> rows(n);
        std::iota(rows.begin(), rows.end(), 0);
        std::vector<double> lo(n, 0), hi(n, SAMPLE_KEEP), rank(n, rank0);  // bracket for the sample rank of each user
        std::vector<uint64_t> theta, sample_host;
        std::vector<uint32_t> count;
        for (int attempt = 0; !rows.empty(); attempt++) {
            if (attempt > 24) throw std::runtime_error("top-K threshold search did not converge");
            const int m = (int)rows.size();
            CUDA_OK(cudaMemcpy(rows_, rows.data(), m * sizeof(int32_t), cudaMemcpyHostToDevice));
            const int padded = (m + UT - 1) / UT * UT;
            pack_users<<<(padded * d_ + 255) / 256, 256>>>(src, rows_, m, d_, users_);
            CUDA_OK(cudaMemset(theta_, 0, (size_t)m * sizeof(uint64_t)));
            if (sampled) {
                if (attempt == 0) {
                    mark(stats.other_ms);
                    pass(m, SAMPLE_TILES, n_sample, SAMPLE_KEEP, stats.sample_ms, stats.sample_ms);
                    copy_sample<<<(m * SAMPLE_KEEP + 255) / 256, 256>>>(cand_, (uint64_t*)sample_, m);
                }
                theta.resize(m);
                if (attempt == 0) {
                    // Every user starts at the same rank, so gather one column instead of the whole sample.
                    CUDA_OK(cudaMemcpy2D(theta.data(), sizeof(uint64_t), (uint64_t*)sample_ + rank0,
                                         SAMPLE_KEEP * sizeof(uint64_t), sizeof(uint64_t), m, cudaMemcpyDeviceToHost));
                } else {
                    for (int i = 0; i < m; i++)
                        CUDA_OK(cudaMemcpy(&theta[i], (uint64_t*)sample_ + (size_t)rows[i] * SAMPLE_KEEP + (int)rank[rows[i]],
                                           sizeof(uint64_t), cudaMemcpyDeviceToHost));
                }
                CUDA_OK(cudaMemcpy(theta_, theta.data(), m * sizeof(uint64_t), cudaMemcpyHostToDevice));
            }
            mark(stats.other_ms);
            pass(m, tiles_, n_, k, stats.score_ms, stats.sort_ms);
            stats.passes++;
            emit<<<(m * k + 255) / 256, 256>>>(cand_, rows_, count_, m, k, idx, score);
            count.resize(m);
            CUDA_OK(cudaMemcpy(count.data(), count_, m * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            std::vector<int32_t> again;
            for (int i = 0; i < m; i++) {
                const int u = rows[i];
                if (count[i] >= (uint32_t)k && count[i] <= CAP) continue;
                if (count[i] < (uint32_t)k) lo[u] = rank[u]; else hi[u] = rank[u];
                double next = count[i] < (uint32_t)k ? std::min(rank[u] * 2 + 1, (lo[u] + hi[u]) / 2) : (lo[u] + hi[u]) / 2;
                rank[u] = std::floor(next);
                again.push_back(u);
            }
            stats.retried_users += (int)again.size();
            rows.swap(again);
        }
        if (!dev) {
            CUDA_OK(cudaMemcpy(out_idx + (size_t)begin * k, out_idx_, (size_t)n * k * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(out_score + (size_t)begin * k, out_score_, (size_t)n * k * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    CUDA_OK(cudaDeviceSynchronize());
    mark(stats.other_ms);
    return stats;
}
