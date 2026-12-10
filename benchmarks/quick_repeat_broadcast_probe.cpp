// Quick probe for Qwen3-Next's interleaved Q/K head-repeat elimination.
// This is a microbenchmark, not an end-to-end llama.cpp result.
// Build: c++ -O3 -march=native -ffast-math -std=c++17 benchmarks/quick_repeat_broadcast_probe.cpp -o /tmp/repeat-probe
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using clock_type = std::chrono::steady_clock;
static volatile double sink;

static void expand_interleaved(const float * src, float * dst, int D, int Hk, int R, int T) {
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < Hk; ++h)
            for (int r = 0; r < R; ++r)
                std::copy_n(src + (t*Hk + h)*D, D, dst + (t*(Hk*R) + h*R + r)*D);
}

static double consume_repeated(const float * q, const float * k, const float * w, int D, int Hv, int T) {
    double sum = 0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < Hv; ++h) {
            const int off = (t*Hv + h)*D;
            for (int d = 0; d < D; ++d) sum += q[off+d]*w[d] + k[off+d]*w[d];
        }
    return sum;
}

static double consume_broadcast(const float * q, const float * k, const float * w,
                                int D, int Hk, int R, int T) {
    double sum = 0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < Hk*R; ++h) {
            // Qwen3-Next's repeat sequence is INTERLEAVED:
            // expanded head h reads original head floor(h / repeat_factor).
            const int off = (t*Hk + h/R)*D;
            for (int d = 0; d < D; ++d) sum += q[off+d]*w[d] + k[off+d]*w[d];
        }
    return sum;
}

template<class F> static double bench(F fn, int reps) {
    const auto start = clock_type::now();
    double result = 0;
    for (int i = 0; i < reps; ++i) result += fn();
    const auto end = clock_type::now();
    sink = result;
    return std::chrono::duration<double, std::micro>(end-start).count()/reps;
}

int main() {
    for (int T : {1, 8, 32, 128}) for (int R : {2, 4}) {
        constexpr int D = 128, Hk = 4;
        const int Hv = Hk*R;
        const size_t n = size_t(D)*Hk*T;
        std::vector<float> q(n), k(n), qr(n*R), kr(n*R), w(D);
        for (size_t i = 0; i < n; ++i) { q[i] = std::sin(double(i)*.01); k[i] = std::cos(double(i)*.013); }
        for (int i = 0; i < D; ++i) w[i] = std::sin(i*.1);
        expand_interleaved(q.data(), qr.data(), D, Hk, R, T);
        expand_interleaved(k.data(), kr.data(), D, Hk, R, T);

        const double reference = consume_repeated(qr.data(), kr.data(), w.data(), D, Hv, T);
        const double candidate = consume_broadcast(q.data(), k.data(), w.data(), D, Hk, R, T);
        const double error = std::abs(reference-candidate);
        if (error != 0) { std::fprintf(stderr, "PARITY FAILURE T=%d R=%d error=%.9g\n", T, R, error); return 1; }

        const int reps = std::max(100, 20000/T);
        const double old_us = bench([&] {
            expand_interleaved(q.data(), qr.data(), D, Hk, R, T);
            expand_interleaved(k.data(), kr.data(), D, Hk, R, T);
            return consume_repeated(qr.data(), kr.data(), w.data(), D, Hv, T);
        }, reps);
        const double new_us = bench([&] {
            return consume_broadcast(q.data(), k.data(), w.data(), D, Hk, R, T);
        }, reps);
        std::printf("T=%d R=%d bytes_avoided=%zu parity_abs=%.3g old_us=%.3f broadcast_us=%.3f ratio=%.3fx\n",
                    T, R, 2*n*R*sizeof(float), error, old_us, new_us, old_us/new_us);
    }
}
