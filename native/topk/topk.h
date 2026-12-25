#pragma once
#include <cstdint>
#include <cstddef>

// Exact top-K inner-product search on one GPU.
// Results are ordered by (score descending, item index ascending), so they are deterministic even with ties.
struct TopKStats {
    int passes = 0;         // full catalog passes, 1 per chunk unless a threshold had to be corrected
    int retried_users = 0;  // users whose sampled threshold was too tight or too loose
    // Milliseconds per stage, filled only when profiling is on (it waits for the GPU after every stage)
    double sample_ms = 0, score_ms = 0, sort_ms = 0, other_ms = 0;
};

class TopKIndex {
public:
    TopKIndex(const float* items, int n_items, int dim, int max_batch);  // host pointer, row-major
    ~TopKIndex();
    TopKIndex(const TopKIndex&) = delete;
    TopKIndex& operator=(const TopKIndex&) = delete;

    // users: n x dim, out_idx: n x k, out_score: n x k. All are host pointers, or all device pointers.
    TopKStats search(const float* users, int n, int k, int32_t* out_idx, float* out_score, bool device_ptrs);

    size_t device_bytes() const { return bytes_; }
    int n_items() const { return n_; }
    int dim() const { return d_; }
    bool profile = false;

private:
    void* alloc(size_t bytes);
    int n_, d_, tiles_, max_batch_;
    size_t bytes_ = 0;
    float *items_ = nullptr, *users_raw_ = nullptr, *users_ = nullptr, *sample_ = nullptr, *out_score_ = nullptr;
    int32_t *perm_ = nullptr, *out_idx_ = nullptr, *rows_ = nullptr;
    uint32_t* count_ = nullptr;
    uint64_t *cand_ = nullptr, *theta_ = nullptr;
};
