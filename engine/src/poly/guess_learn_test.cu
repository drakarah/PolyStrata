// src/poly/guess_learn_test.cu - the learned expert guesses' kernels (STRATA_POLY_GUESS_LEARN): guess_finish() and
// guess_learn() against the same sums on the host, and the loop the engine runs (gemv_f32() for x P^T and z M^T, as
// lin() makes them for a few rows, then guess_finish() and guess_learn()) learning a hidden linear router: the gap
// between its guess and that router's scores must fall to a small part of what it was.
//
// usage: poly_guess_learn_test   (exit 0: all checks passed; 77: no card)
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using namespace strata::poly;

float* dev(const std::vector<float>& h) {
    float* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(float));
    cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}

std::vector<float> host(const float* d, size_t n) {
    std::vector<float> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    return h;
}

// largest |a - b| over the root mean square of b (float sums in another order than the host's double ones)
double rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0, ss = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(double(a[i]) - b[i]));
        ss += double(b[i]) * b[i];
    }
    return m / std::sqrt(ss / double(b.size()) + 1e-30);
}

int finish_and_learn(std::mt19937& rng, int rows, int r, int E) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> zr(size_t(rows) * r), cr(size_t(rows) * E), sc(size_t(rows) * E), truth(sc.size()),
        M(size_t(E) * r);
    for (float& v : zr) v = nd(rng);
    for (float& v : cr) v = nd(rng);
    for (float& v : sc) v = nd(rng);
    for (float& v : truth) v = nd(rng);
    for (float& v : M) v = 0.1f * nd(rng);
    const float mu = 0.6f;
    // host
    std::vector<float> z_h(zr.size()), sc_h(sc), pred_h(sc.size()), M_h(M);
    for (int t = 0; t < rows; ++t) {
        double ss = 0;
        for (int k = 0; k < r; ++k) ss += double(zr[size_t(t) * r + k]) * zr[size_t(t) * r + k];
        const double inv = 1.0 / std::sqrt(ss);
        for (int k = 0; k < r; ++k) z_h[size_t(t) * r + k] = float(zr[size_t(t) * r + k] * inv);
        for (int e = 0; e < E; ++e) {
            sc_h[size_t(t) * E + e] = float(sc[size_t(t) * E + e] + cr[size_t(t) * E + e] * inv);
            pred_h[size_t(t) * E + e] = sc_h[size_t(t) * E + e];
        }
    }
    for (int e = 0; e < E; ++e)
        for (int k = 0; k < r; ++k) {
            double g = 0;
            for (int t = 0; t < rows; ++t)
                g += double(z_h[size_t(t) * r + k]) * (double(truth[size_t(t) * E + e]) - pred_h[size_t(t) * E + e]);
            M_h[size_t(e) * r + k] = float(M[size_t(e) * r + k] + mu * g);
        }
    // card
    float *d_zr = dev(zr), *d_cr = dev(cr), *d_sc = dev(sc), *d_truth = dev(truth), *d_M = dev(M);
    float *d_z = nullptr, *d_pred = nullptr;
    cudaMalloc(&d_z, zr.size() * sizeof(float));
    cudaMalloc(&d_pred, sc.size() * sizeof(float));
    guess_finish(d_zr, d_cr, rows, r, E, d_sc, d_z, d_pred, nullptr);
    guess_learn(d_z, rows, r, d_M, E, d_truth, d_pred, mu, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL kernels: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    const double dz = rel_diff(host(d_z, z_h.size()), z_h), ds = rel_diff(host(d_sc, sc_h.size()), sc_h),
                 dp = rel_diff(host(d_pred, pred_h.size()), pred_h), dm = rel_diff(host(d_M, M_h.size()), M_h);
    for (float* p : {d_zr, d_cr, d_sc, d_truth, d_M, d_z, d_pred}) cudaFree(p);
    const bool ok = dz < 1e-5 && ds < 1e-5 && dp < 1e-5 && dm < 1e-5;
    std::printf("%s finish/learn rows %2d r %3d experts %3d: largest relative difference z %.2g, scores %.2g, "
                "pred %.2g, M %.2g (over each one's RMS)\n", ok ? "PASS" : "FAIL", rows, r, E, dz, ds, dp, dm);
    return ok ? 0 : 1;
}

// The engine's loop on made-up layers: the next router W x is the raw guess, the scores to learn are W x + A x, and the
// inputs are RMS-normed and lie close to a space of 16 dimensions, which the projection to r = 32 keeps.
int learns(std::mt19937& rng) {
    const int n_in = 256, E = 64, r = 32, rows = 2, steps = 1000;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> W(size_t(E) * n_in), A(size_t(E) * n_in), P(size_t(r) * n_in), M(size_t(E) * r, 0.f);
    for (float& v : W) v = nd(rng) / std::sqrt(float(n_in));
    // A: the part the router does not see, low rank (as a layer's change to the residual stream mostly is)
    std::vector<float> U(size_t(E) * 4), V(size_t(4) * n_in);
    for (float& v : U) v = nd(rng);
    for (float& v : V) v = nd(rng) / std::sqrt(float(n_in));
    for (int e = 0; e < E; ++e)
        for (int k = 0; k < n_in; ++k) {
            float a = 0;
            for (int q = 0; q < 4; ++q) a += U[size_t(e) * 4 + q] * V[size_t(q) * n_in + k];
            A[size_t(e) * n_in + k] = a;
        }
    for (float& v : P) v = nd(rng) / std::sqrt(float(r));
    // the inputs: 16 factors spread over n_in values, as hidden states lie close to a space of few dimensions
    const int f = 16;
    std::vector<float> B(size_t(n_in) * f), fac(size_t(rows) * f);
    for (float& v : B) v = nd(rng);
    float *d_P = dev(P), *d_M = dev(M), *d_x = nullptr, *d_zr = nullptr, *d_cr = nullptr, *d_sc = nullptr,
          *d_z = nullptr, *d_pred = nullptr, *d_truth = nullptr;
    cudaMalloc(&d_x, size_t(rows) * n_in * sizeof(float));
    cudaMalloc(&d_zr, size_t(rows) * r * sizeof(float));
    cudaMalloc(&d_cr, size_t(rows) * E * sizeof(float));
    cudaMalloc(&d_sc, size_t(rows) * E * sizeof(float));
    cudaMalloc(&d_z, size_t(rows) * r * sizeof(float));
    cudaMalloc(&d_pred, size_t(rows) * E * sizeof(float));
    cudaMalloc(&d_truth, size_t(rows) * E * sizeof(float));
    double first = 0, last = 0;
    std::vector<float> x(size_t(rows) * n_in), sc(size_t(rows) * E), truth(sc.size());
    for (int s = 0; s < steps; ++s) {
        for (float& v : fac) v = nd(rng);
        for (int t = 0; t < rows; ++t)
            for (int k = 0; k < n_in; ++k) {
                float a = 0;
                for (int q = 0; q < f; ++q) a += B[size_t(k) * f + q] * fac[size_t(t) * f + q];
                x[size_t(t) * n_in + k] = a / std::sqrt(float(f)) + 0.05f * nd(rng);
            }
        for (int t = 0; t < rows; ++t) {   // RMS-normed, as the router's input is
            double ss = 0;
            for (int k = 0; k < n_in; ++k) ss += double(x[size_t(t) * n_in + k]) * x[size_t(t) * n_in + k];
            const float inv = float(1.0 / std::sqrt(ss / n_in));
            for (int k = 0; k < n_in; ++k) x[size_t(t) * n_in + k] *= inv;
        }
        for (int t = 0; t < rows; ++t)
            for (int e = 0; e < E; ++e) {
                float g = 0, a = 0;
                for (int k = 0; k < n_in; ++k) {
                    g += W[size_t(e) * n_in + k] * x[size_t(t) * n_in + k];
                    a += A[size_t(e) * n_in + k] * x[size_t(t) * n_in + k];
                }
                sc[size_t(t) * E + e] = g;
                truth[size_t(t) * E + e] = g + a;
            }
        cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sc, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_truth, truth.data(), truth.size() * sizeof(float), cudaMemcpyHostToDevice);
        gemv_f32(d_P, d_x, d_zr, n_in, r, r, rows, nullptr);
        gemv_f32(d_M, d_zr, d_cr, r, E, E, rows, nullptr);
        guess_finish(d_zr, d_cr, rows, r, E, d_sc, d_z, d_pred, nullptr);
        const std::vector<float> pred = host(d_pred, sc.size());
        double err = 0;
        for (size_t i = 0; i < pred.size(); ++i) err += double(pred[i] - truth[i]) * (pred[i] - truth[i]);
        if (s < 50) first += err;
        if (s >= steps - 50) last += err;
        guess_learn(d_z, rows, r, d_M, E, d_truth, d_pred, 0.6f, nullptr);
    }
    for (float* p : {d_P, d_M, d_x, d_zr, d_cr, d_sc, d_z, d_pred, d_truth}) cudaFree(p);
    const bool ok = cudaDeviceSynchronize() == cudaSuccess && last < 0.2 * first;
    std::printf("%s learning: squared gap to the router's scores, last 50 steps %.1f%% of the first 50\n",
                ok ? "PASS" : "FAIL", 100.0 * last / first);
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("SKIP no card\n");
        return 77;
    }
    std::mt19937 rng(7);
    int bad = 0;
    for (int rows : {1, 3, 16})
        for (int r : {32, 64, 256}) bad += finish_and_learn(rng, rows, r, 256);
    bad += finish_and_learn(rng, 4, 64, 128);
    bad += learns(rng);
    std::printf(bad ? "FAIL %d checks\n" : "PASS all\n", bad);
    return bad ? 1 : 0;
}
