// Optimized Native C++20 Gated DeltaNet kernel: zero heap allocs (stack arrays),
// AVX-512 FMA auto-vectorization + OpenMP with small-work single-thread fast path.

#include <cstddef>
#include <omp.h>

static inline void gdn_head_f32(
    const float* __restrict__ q_bh,
    const float* __restrict__ k_bh,
    const float* __restrict__ v_bh,
    const float* __restrict__ a_bh,
    const float* __restrict__ b_bh,
    float* __restrict__ s,
    float* __restrict__ o_bh,
    std::size_t t,
    std::size_t dk,
    std::size_t dv,
    float scale
) {
    alignas(64) float pred[256];
    alignas(64) float err[256];

    for (std::size_t step = 0; step < t; ++step) {
        const float* __restrict__ qt = q_bh + step * dk;
        const float* __restrict__ kt = k_bh + step * dk;
        const float* __restrict__ vt = v_bh + step * dv;
        float* __restrict__ ot = o_bh + step * dv;
        const float alpha = a_bh[step];
        const float beta = b_bh[step];

        #pragma omp simd
        for (std::size_t j = 0; j < dv; ++j) pred[j] = 0.0f;

        for (std::size_t d = 0; d < dk; ++d) {
            float* __restrict__ row = s + d * dv;
            const float kd = kt[d];
            #pragma omp simd
            for (std::size_t j = 0; j < dv; ++j) {
                const float sval = row[j] * alpha;
                row[j] = sval;
                pred[j] += kd * sval;
            }
        }

        #pragma omp simd
        for (std::size_t j = 0; j < dv; ++j) {
            err[j] = beta * (vt[j] - pred[j]);
            ot[j] = 0.0f;
        }

        for (std::size_t d = 0; d < dk; ++d) {
            float* __restrict__ row = s + d * dv;
            const float kd = kt[d];
            const float qd = qt[d] * scale;
            #pragma omp simd
            for (std::size_t j = 0; j < dv; ++j) {
                const float sval = row[j] + kd * err[j];
                row[j] = sval;
                ot[j] += qd * sval;
            }
        }
    }
}

extern "C" void gdn_forward_f32(
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ a_all,
    const float* __restrict__ b_all,
    float* __restrict__ s_all,
    float* __restrict__ o_all,
    std::size_t b,
    std::size_t h,
    std::size_t t,
    std::size_t dk,
    std::size_t dv,
    float scale
) {
    const std::size_t bh = b * h;
    if (bh * t <= 64) {
        for (std::size_t idx = 0; idx < bh; ++idx) {
            gdn_head_f32(
                q_all + idx * t * dk, k_all + idx * t * dk, v_all + idx * t * dv,
                a_all + idx * t, b_all + idx * t, s_all + idx * dk * dv,
                o_all + idx * t * dv, t, dk, dv, scale
            );
        }
        return;
    }

    #pragma omp parallel for schedule(static)
    for (std::size_t idx = 0; idx < bh; ++idx) {
        gdn_head_f32(
            q_all + idx * t * dk, k_all + idx * t * dk, v_all + idx * t * dv,
            a_all + idx * t, b_all + idx * t, s_all + idx * dk * dv,
            o_all + idx * t * dv, t, dk, dv, scale
        );
    }
}
