#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

namespace fs = std::filesystem;

namespace {

static inline uint32_t del1_bin(uint32_t x, int p) {
    return ((x >> (p + 1)) << p) | (x & ((1u << p) - 1u));
}

static inline uint32_t rev_bin(uint32_t x, int len) {
    uint32_t r = 0;
    for (int i = 0; i < len; ++i) r = (r << 1) | ((x >> i) & 1u);
    return r;
}

static inline uint32_t del1_q4(uint32_t x, int p) {
    const int s = 2 * p;
    const uint32_t mask = (1u << s) - 1u;
    return ((x >> (s + 2)) << s) | (x & mask);
}

static inline uint32_t rev_q4(uint32_t x, int len) {
    uint32_t r = 0;
    for (int i = 0; i < len; ++i) r = (r << 2) | ((x >> (2 * i)) & 3u);
    return r;
}

static inline uint32_t rot_q4(uint32_t x, int len, uint32_t shift) {
    shift &= 3u;
    if (shift == 0) return x;
    uint32_t out = 0;
    for (int i = 0; i < len; ++i) {
        uint32_t d = ((x >> (2 * i)) + shift) & 3u;
        out |= (d << (2 * i));
    }
    return out;
}

static inline bool is_bio_dna(uint32_t x, int n) {
    int gc = 0;
    uint32_t prev = 4u;
    int run = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t d = (x >> (2 * i)) & 3u;
        if (d == 1u || d == 2u) gc++;
        if (d == prev) {
            run++;
            if (run > 2) return false;
        } else {
            prev = d;
            run = 1;
        }
    }
    return gc >= (n / 2) && gc <= ((n + 1) / 2);
}

static int compute_d3_bin(uint32_t x, int n, uint32_t* buf) {
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t xi = del1_bin(x, i);
        for (int j = i; j < n - 1; ++j) {
            uint32_t xij = del1_bin(xi, j);
            for (int k = j; k < n - 2; ++k) {
                buf[cnt++] = del1_bin(xij, k);
            }
        }
    }
    std::sort(buf, buf + cnt);
    return static_cast<int>(std::unique(buf, buf + cnt) - buf);
}

static int compute_d2_q4(uint32_t x, int n, uint32_t* buf) {
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t xi = del1_q4(x, i);
        for (int j = i; j < n - 1; ++j) {
            buf[cnt++] = del1_q4(xi, j);
        }
    }
    std::sort(buf, buf + cnt);
    return static_cast<int>(std::unique(buf, buf + cnt) - buf);
}

struct SymOrbits {
    uint32_t M = 0;
    std::vector<uint32_t> canon_rep;  // orbit representative per y
    std::vector<std::vector<uint32_t>> orbits;

    void init_v4_bin(int ylen) {
        M = 1u << ylen;
        const uint32_t mask = M - 1u;
        canon_rep.resize(M);
        std::vector<int32_t> oid(M, -1);
        for (uint32_t y = 0; y < M; ++y) {
            uint32_t ry = rev_bin(y, ylen);
            uint32_t rep = std::min({y, y ^ mask, ry, ry ^ mask});
            canon_rep[y] = rep;
            if (rep == y) {
                oid[rep] = static_cast<int32_t>(orbits.size());
                orbits.push_back({});
            }
        }
        for (uint32_t y = 0; y < M; ++y) {
            orbits[oid[canon_rep[y]]].push_back(y);
        }
    }

    void init_q4(int ylen, bool full_d4) {
        M = 1u << (2 * ylen);
        const uint32_t mask = M - 1u;
        canon_rep.resize(M);
        std::vector<int32_t> oid(M, -1);
        for (uint32_t y = 0; y < M; ++y) {
            uint32_t rep = y;
            if (full_d4) {
                uint32_t ry = rev_q4(y, ylen);
                for (uint32_t s = 0; s < 4; ++s) {
                    uint32_t a = rot_q4(y, ylen, s);
                    uint32_t b = rot_q4(ry, ylen, s);
                    rep = std::min(rep, std::min(a, a ^ mask));
                    rep = std::min(rep, std::min(b, b ^ mask));
                }
            } else {
                uint32_t ry = rev_q4(y, ylen);
                rep = std::min({y, y ^ mask, ry, ry ^ mask});
            }
            canon_rep[y] = rep;
            if (rep == y) {
                oid[rep] = static_cast<int32_t>(orbits.size());
                orbits.push_back({});
            }
        }
        for (uint32_t y = 0; y < M; ++y) {
            orbits[oid[canon_rep[y]]].push_back(y);
        }
    }

    void symmetrize(std::vector<double>& w) const {
        for (const auto& orb : orbits) {
            double s = 0.0;
            for (uint32_t y : orb) s += w[y];
            double avg = s / static_cast<double>(orb.size());
            for (uint32_t y : orb) w[y] = avg;
        }
    }
};

struct ForwardHypergraph {
    int q = 2;
    int n = 0;
    int s = 0;
    std::string mode;
    uint32_t N_active = 0;
    uint32_t N_total = 0;
    uint32_t M = 0;
    std::vector<uint64_t> d_off;
    std::vector<uint32_t> d_data;
    SymOrbits sym;
};

static ForwardHypergraph build_hypergraph(const std::string& mode, int n, int threads) {
    auto t0 = std::chrono::steady_clock::now();
    ForwardHypergraph hg;
    hg.n = n;
    hg.mode = mode;

    std::vector<uint32_t> active_x;
    if (mode == "binary_s3") {
        hg.q = 2;
        hg.s = 3;
        hg.N_total = 1u << n;
        hg.M = 1u << (n - 3);
        hg.N_active = hg.N_total;
        hg.sym.init_v4_bin(n - 3);
    } else if (mode == "dna_s2") {
        hg.q = 4;
        hg.s = 2;
        hg.N_total = 1u << (2 * n);
        hg.M = 1u << (2 * (n - 2));
        hg.N_active = hg.N_total;
        hg.sym.init_q4(n - 2, true);
    } else if (mode == "dna_bio_s2") {
        hg.q = 4;
        hg.s = 2;
        hg.N_total = 1u << (2 * n);
        hg.M = 1u << (2 * (n - 2));
        for (uint32_t x = 0; x < hg.N_total; ++x) {
            if (is_bio_dna(x, n)) active_x.push_back(x);
        }
        hg.N_active = static_cast<uint32_t>(active_x.size());
        hg.sym.init_q4(n - 2, false);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        std::exit(2);
    }

    const uint32_t N = hg.N_active;
    std::vector<uint16_t> d_size(N, 0);

    #pragma omp parallel num_threads(threads)
    {
        uint32_t buf[2048];
        #pragma omp for schedule(dynamic, 1024)
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t x = (mode == "dna_bio_s2") ? active_x[i] : i;
            int cnt = (hg.q == 2) ? compute_d3_bin(x, n, buf) : compute_d2_q4(x, n, buf);
            d_size[i] = static_cast<uint16_t>(cnt);
        }
    }

    hg.d_off.resize(static_cast<size_t>(N) + 1, 0);
    for (uint32_t i = 0; i < N; ++i) {
        hg.d_off[i + 1] = hg.d_off[i] + d_size[i];
    }
    const uint64_t nnz = hg.d_off[N];
    hg.d_data.resize(nnz);

    #pragma omp parallel num_threads(threads)
    {
        uint32_t buf[2048];
        #pragma omp for schedule(dynamic, 1024)
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t x = (mode == "dna_bio_s2") ? active_x[i] : i;
            int cnt = (hg.q == 2) ? compute_d3_bin(x, n, buf) : compute_d2_q4(x, n, buf);
            uint64_t off = hg.d_off[i];
            for (int k = 0; k < cnt; ++k) hg.d_data[off + k] = buf[k];
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(2)
              << "[HG " << mode << "] n=" << n << " N_act=" << N << "/" << hg.N_total
              << " M=" << hg.M << " nnz=" << nnz
              << " orbits=" << hg.sym.orbits.size()
              << " build=" << std::chrono::duration<double>(t1 - t0).count() << "s\n"
              << std::flush;
    return hg;
}

struct DualCert {
    bool valid = false;
    uint64_t certified_ub = std::numeric_limits<uint64_t>::max();
    uint64_t B = 0;
    uint64_t sum_a = 0;
    double exact_ratio = std::numeric_limits<double>::infinity();
    double elapsed_s = 0.0;
    std::vector<uint64_t> a;
};

static DualCert verify_exact_int(const ForwardHypergraph& hg, const std::vector<double>& w, int threads) {
    const uint32_t N = hg.N_active;
    const uint32_t M = hg.M;
    double w_max = 0.0;
    for (uint32_t y = 0; y < M; ++y) {
        if (w[y] > w_max) w_max = w[y];
    }
    if (!(w_max > 0.0) || !std::isfinite(w_max)) {
        return DualCert{};
    }

    std::vector<uint64_t> a(M, 0);
    uint64_t g = 0;
    for (uint32_t y = 0; y < M; ++y) {
        double v = (w[y] > 0.0 && std::isfinite(w[y])) ? (w[y] / w_max) : 0.0;
        long long qv = std::llround(1e9 * v);
        uint64_t ay = (qv <= 0) ? 0ULL : static_cast<uint64_t>(qv);
        a[y] = ay;
        g = std::gcd(g, ay);
    }
    if (g == 0) return DualCert{};
    if (g > 1) {
        for (uint32_t y = 0; y < M; ++y) a[y] /= g;
    }

    __uint128_t sum_128 = 0;
    for (uint32_t y = 0; y < M; ++y) sum_128 += a[y];
    if (sum_128 == 0 || sum_128 > std::numeric_limits<uint64_t>::max()) {
        std::cerr << "ERROR: integer dual sum_a overflow or zero!\n";
        std::exit(1);
    }
    const uint64_t sum_a = static_cast<uint64_t>(sum_128);

    uint64_t min_ball = std::numeric_limits<uint64_t>::max();
    #pragma omp parallel num_threads(threads) reduction(min : min_ball)
    {
        #pragma omp for schedule(static)
        for (uint32_t i = 0; i < N; ++i) {
            uint64_t beg = hg.d_off[i];
            uint64_t end = hg.d_off[i + 1];
            uint64_t s = 0;
            for (uint64_t p = beg; p < end; ++p) s += a[hg.d_data[p]];
            if (s < min_ball) min_ball = s;
        }
    }

    if (min_ball == 0 || min_ball == std::numeric_limits<uint64_t>::max()) {
        return DualCert{};
    }

    DualCert res;
    res.valid = true;
    res.B = min_ball;
    res.sum_a = sum_a;
    res.certified_ub = sum_a / min_ball;
    res.exact_ratio = static_cast<double>(static_cast<long double>(sum_a) / static_cast<long double>(min_ball));
    res.a = std::move(a);
    return res;
}

static DualCert optimize_dual(const ForwardHypergraph& hg, int steps, int threads) {
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t N = hg.N_active;
    const uint32_t M = hg.M;

    std::vector<double> cov(N, 0.0);
    std::vector<double> deg_y(M, 0.0);
    std::vector<double> inv_ball_sum(M, 0.0);
    {
        std::vector<std::vector<double>> loc_deg(threads, std::vector<double>(M, 0.0));
        std::vector<std::vector<double>> loc_inv(threads, std::vector<double>(M, 0.0));
        #pragma omp parallel num_threads(threads)
        {
            int tid = omp_get_thread_num();
            auto& ld = loc_deg[tid];
            auto& li = loc_inv[tid];
            #pragma omp for schedule(static)
            for (uint32_t i = 0; i < N; ++i) {
                uint64_t beg = hg.d_off[i];
                uint64_t end = hg.d_off[i + 1];
                double sz = static_cast<double>(end - beg);
                double inv_sz = (sz > 0.0) ? (1.0 / sz) : 0.0;
                for (uint64_t p = beg; p < end; ++p) {
                    uint32_t y = hg.d_data[p];
                    ld[y] += 1.0;
                    li[y] += inv_sz;
                }
            }
        }
        for (int t = 0; t < threads; ++t) {
            for (uint32_t y = 0; y < M; ++y) {
                deg_y[y] += loc_deg[t][y];
                inv_ball_sum[y] += loc_inv[t][y];
            }
        }
    }

    // Track global best weight vector across multiple initialization & update schedules
    std::vector<double> best_w(M, 1.0);
    DualCert best_eval = verify_exact_int(hg, best_w, threads);
    if (!best_eval.valid) {
        std::cerr << "ERROR: initial uniform dual certificate failed!\n";
        std::exit(1);
    }

    auto evaluate_cand = [&](const std::vector<double>& cand) {
        double tot = 0.0;
        for (uint32_t y = 0; y < M; ++y) tot += cand[y];
        double min_c = std::numeric_limits<double>::infinity();
        #pragma omp parallel num_threads(threads) reduction(min : min_c)
        {
            #pragma omp for schedule(static)
            for (uint32_t i = 0; i < N; ++i) {
                uint64_t beg = hg.d_off[i];
                uint64_t end = hg.d_off[i + 1];
                double s = 0.0;
                for (uint64_t p = beg; p < end; ++p) s += cand[hg.d_data[p]];
                if (s < min_c) min_c = s;
            }
        }
        if (!(min_c > 0.0)) return;
        double r = tot / min_c;
        if (r < best_eval.exact_ratio * (1.0 + 1e-8) ||
            static_cast<uint64_t>(std::floor(r)) < best_eval.certified_ub) {
            DualCert exact = verify_exact_int(hg, cand, threads);
            if (exact.valid && (exact.certified_ub < best_eval.certified_ub ||
                (exact.certified_ub == best_eval.certified_ub && exact.exact_ratio < best_eval.exact_ratio))) {
                best_eval = std::move(exact);
                best_w = cand;
            }
        }
    };

    auto run_schedule = [&](int sched_id, int sched_steps) {
        std::vector<double> w(M, 1.0);
        if (sched_id == 0) {
            // Heuristic Kulkarni-Kiyavash init: emphasize subsequences appearing in tiny balls
            for (uint32_t y = 0; y < M; ++y) {
                if (deg_y[y] <= 0.0) {
                    w[y] = 1e-14;
                } else {
                    double avg_inv = inv_ball_sum[y] / deg_y[y];
                    w[y] = std::max(1e-12, std::pow(avg_inv, 1.25));
                }
            }
        } else {
            // Warm-start from current best_w for sharp Polyak + Mirror Prox polish
            w = best_w;
        }
        hg.sym.symmetrize(w);
        auto normalize_w = [&](std::vector<double>& vec) {
            double tot = 0.0;
            for (uint32_t y = 0; y < M; ++y) {
                if (deg_y[y] <= 0.0) vec[y] = 1e-14;
                else if (vec[y] < 1e-13 * M) vec[y] = 1e-13 * M;
                tot += vec[y];
            }
            double scale = static_cast<double>(M) / tot;
            for (uint32_t y = 0; y < M; ++y) vec[y] *= scale;
        };
        normalize_w(w);
        evaluate_cand(w);

        std::vector<double> w_avg = w;
        std::vector<double> m_grad(M, 0.0);
        std::vector<double> v_grad(M, 0.0);
        std::vector<double> theta(M, 0.0);
        for (uint32_t y = 0; y < M; ++y) theta[y] = std::log(std::max(w[y], 1e-15));

        std::vector<double> grad_y(M, 0.0);
        std::vector<std::vector<double>> loc_grad(threads, std::vector<double>(M, 0.0));

        const int half = std::max(1, sched_steps / 2);
        for (int t = 1; t <= sched_steps; ++t) {
            double min_c = std::numeric_limits<double>::infinity();
            double sum_c = 0.0;
            #pragma omp parallel num_threads(threads) reduction(min : min_c) reduction(+ : sum_c)
            {
                #pragma omp for schedule(static)
                for (uint32_t i = 0; i < N; ++i) {
                    uint64_t beg = hg.d_off[i];
                    uint64_t end = hg.d_off[i + 1];
                    double s = 0.0;
                    for (uint64_t p = beg; p < end; ++p) s += w[hg.d_data[p]];
                    cov[i] = s;
                    sum_c += s;
                    if (s < min_c) min_c = s;
                }
            }
            double mean_c = sum_c / static_cast<double>(N);
            double target = min_c;
            double beta = 0.0;
            double thresh = 0.0;
            bool soft_phase = (t <= half);
            if (soft_phase) {
                double frac = static_cast<double>(t) / static_cast<double>(half);
                double scale_cov = std::max(min_c, 1e-6);
                double b_max = (sched_id == 0) ? 80.0 : 320.0;
                beta = (3.5 + b_max * frac * frac) / scale_cov;
            } else {
                double rem = 1.0 - static_cast<double>(t - half) / static_cast<double>(std::max(1, sched_steps - half));
                thresh = min_c + std::max(1e-7 * mean_c, 0.015 * min_c * rem);
            }

            std::vector<double> loc_qsum(threads, 0.0);
            std::vector<double> q_row(N, 0.0);
            #pragma omp parallel num_threads(threads)
            {
                int tid = omp_get_thread_num();
                double lsum = 0.0;
                #pragma omp for schedule(static)
                for (uint32_t i = 0; i < N; ++i) {
                    double qv = 0.0;
                    if (soft_phase) {
                        double arg = -(cov[i] - target) * beta;
                        qv = (arg > -55.0) ? std::exp(arg) : 0.0;
                    } else {
                        qv = (cov[i] <= thresh) ? 1.0 : 0.0;
                    }
                    q_row[i] = qv;
                    lsum += qv;
                }
                loc_qsum[tid] = lsum;
            }
            double q_total = 0.0;
            for (int tid = 0; tid < threads; ++tid) q_total += loc_qsum[tid];
            if (q_total <= 0.0) q_total = 1.0;

            #pragma omp parallel num_threads(threads)
            {
                int tid = omp_get_thread_num();
                auto& lg = loc_grad[tid];
                std::fill(lg.begin(), lg.end(), 0.0);
                const double inv_qt = 1.0 / q_total;
                #pragma omp for schedule(static)
                for (uint32_t i = 0; i < N; ++i) {
                    double qv = q_row[i];
                    if (qv == 0.0) continue;
                    double wgt = qv * inv_qt;
                    uint64_t beg = hg.d_off[i];
                    uint64_t end = hg.d_off[i + 1];
                    for (uint64_t p = beg; p < end; ++p) lg[hg.d_data[p]] += wgt;
                }
            }
            std::fill(grad_y.begin(), grad_y.end(), 0.0);
            for (int tid = 0; tid < threads; ++tid) {
                for (uint32_t y = 0; y < M; ++y) grad_y[y] += loc_grad[tid][y];
            }

            if (sched_id == 0) {
                // Fast Adam-in-log-space Mirror Ascent to jump across large dynamic ranges
                double g_norm = 0.0;
                for (uint32_t y = 0; y < M; ++y) {
                    double g = (deg_y[y] > 0.0) ? (grad_y[y] - w[y] * min_c / static_cast<double>(M)) : 0.0;
                    g_norm += g * g;
                }
                g_norm = std::sqrt(g_norm) + 1e-12;
                const double lr = soft_phase ? (0.35 / std::sqrt(1.0 + 0.02 * t))
                                             : (0.12 / std::sqrt(1.0 + 0.05 * (t - half)));
                const double b1 = 0.85, b2 = 0.99;
                const double c1 = 1.0 - std::pow(b1, t);
                const double c2 = 1.0 - std::pow(b2, t);
                for (uint32_t y = 0; y < M; ++y) {
                    if (deg_y[y] <= 0.0) {
                        w[y] = 1e-14;
                        continue;
                    }
                    double g = (grad_y[y] - w[y] * min_c / static_cast<double>(M)) / g_norm * std::sqrt(static_cast<double>(M));
                    m_grad[y] = b1 * m_grad[y] + (1.0 - b1) * g;
                    v_grad[y] = b2 * v_grad[y] + (1.0 - b2) * g * g;
                    double mh = m_grad[y] / c1;
                    double vh = v_grad[y] / c2;
                    theta[y] += lr * mh / (std::sqrt(vh) + 1e-8);
                    theta[y] = std::clamp(theta[y], -32.0, 20.0);
                    w[y] = std::exp(theta[y]);
                }
                hg.sym.symmetrize(w);
                normalize_w(w);
                for (uint32_t y = 0; y < M; ++y) theta[y] = std::log(std::max(w[y], 1e-15));
            } else {
                // Multiplicative weights polish + Polyak averaging around best_w
                double g_max = 0.0;
                for (uint32_t y = 0; y < M; ++y) {
                    if (grad_y[y] > g_max) g_max = grad_y[y];
                }
                double eta = (sched_id == 1)
                                 ? (soft_phase ? (0.55 / std::sqrt(t + 2.0)) : (0.30 / std::sqrt(t - half + 4.0)))
                                 : (soft_phase ? (0.18 / std::sqrt(t + 2.0)) : (0.08 / std::sqrt(t - half + 4.0)));
                if (g_max > 0.0) {
                    for (uint32_t y = 0; y < M; ++y) {
                        if (deg_y[y] <= 0.0) {
                            w[y] = 1e-14;
                        } else {
                            w[y] *= std::exp(std::clamp(eta * (grad_y[y] / g_max), -4.0, 4.0));
                        }
                    }
                }
                hg.sym.symmetrize(w);
                normalize_w(w);
            }

            if (t > sched_steps / 4) {
                double alpha = 2.0 / static_cast<double>(t - sched_steps / 4 + 2);
                for (uint32_t y = 0; y < M; ++y) {
                    w_avg[y] = (1.0 - alpha) * w_avg[y] + alpha * w[y];
                }
            }

            if ((t % 20 == 0) || (t == sched_steps)) {
                evaluate_cand(w);
                evaluate_cand(w_avg);
            }
        }
    };

    run_schedule(0, steps);
    run_schedule(1, steps);
    run_schedule(2, std::max(100, steps / 2));

    auto t1 = std::chrono::steady_clock::now();
    best_eval.elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    return best_eval;
}

static std::string write_certificate_json(
    const ForwardHypergraph& hg,
    const DualCert& cert,
    const std::string& cert_dir
) {
    if (cert_dir.empty()) return "";
    fs::create_directories(cert_dir);
    std::string prefix;
    bool is_bio = false;
    if (hg.mode == "binary_s3") {
        prefix = "D2_n" + std::to_string(hg.n) + "_s3_ub" + std::to_string(cert.certified_ub);
    } else if (hg.mode == "dna_s2") {
        prefix = "D4_n" + std::to_string(hg.n) + "_s2_ub" + std::to_string(cert.certified_ub);
    } else {
        prefix = "D4_bio_n" + std::to_string(hg.n) + "_s2_ub" + std::to_string(cert.certified_ub);
        is_bio = true;
    }
    fs::path out_path = fs::path(cert_dir) / (prefix + ".json");
    std::ofstream cf(out_path);
    cf << "{\n"
       << "  \"mode\": \"" << hg.mode << "\",\n"
       << "  \"q\": " << hg.q << ",\n"
       << "  \"n\": " << hg.n << ",\n"
       << "  \"s\": " << hg.s << ",\n"
       << "  \"bio\": " << (is_bio ? "true" : "false") << ",\n"
       << "  \"max_run\": " << (is_bio ? "2" : "null") << ",\n"
       << "  \"gc_balanced\": " << (is_bio ? "true" : "false") << ",\n"
       << "  \"N_active\": " << hg.N_active << ",\n"
       << "  \"M_subseq\": " << hg.M << ",\n"
       << "  \"B\": " << cert.B << ",\n"
       << "  \"sum_a\": " << cert.sum_a << ",\n"
       << "  \"certified_ub\": " << cert.certified_ub << ",\n"
       << "  \"a\": [";
    for (size_t i = 0; i < cert.a.size(); ++i) {
        if (i > 0) cf << ",";
        cf << cert.a[i];
    }
    cf << "]\n}\n";
    cf.close();
    return out_path.string();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: " << argv[0]
                  << " <mode: binary_s3|dna_s2|dna_bio_s2> <n_min> <n_max> <steps> <threads> [out_json] [cert_dir]\n";
        return 2;
    }
    std::string mode = argv[1];
    int n_min = std::atoi(argv[2]);
    int n_max = std::atoi(argv[3]);
    int steps = std::atoi(argv[4]);
    int threads = std::atoi(argv[5]);
    std::string out_json = (argc >= 7 && argv[6][0] != '\0') ? argv[6] : ("results/" + mode + "_dual_ub.json");
    std::string cert_dir = (argc >= 8) ? argv[7] : "";
    if (threads < 1) threads = 1;

    std::ofstream jf;
    fs::path p(out_json);
    if (!p.parent_path().empty()) fs::create_directories(p.parent_path());

    // Stream results carefully and build JSON
    std::string json_buf = "[\n";
    bool first = true;

    for (int n = n_min; n <= n_max; ++n) {
        int cur_steps = steps;
        if (mode == "binary_s3" && n >= 19) cur_steps = std::min(steps, 350);
        if (mode != "binary_s3" && n >= 9) cur_steps = std::min(steps, 800);

        ForwardHypergraph hg = build_hypergraph(mode, n, threads);
        DualCert cert = optimize_dual(hg, cur_steps, threads);
        std::string cert_path = write_certificate_json(hg, cert, cert_dir);

        std::cout << std::fixed << std::setprecision(4)
                  << "  -> CERTIFIED INT | mode=" << mode << " q=" << hg.q << " n=" << n << " s=" << hg.s
                  << " | exact_ratio=" << cert.exact_ratio
                  << " (sum_a=" << cert.sum_a << " / B=" << cert.B << ")"
                  << " | certified_UB=" << cert.certified_ub
                  << " (" << std::setprecision(2) << cert.elapsed_s << "s)\n"
                  << std::flush;

        if (!first) json_buf += ",\n";
        first = false;
        std::ostringstream oss;
        oss << std::fixed;
        oss << "  {\n"
            << "    \"mode\": \"" << mode << "\",\n"
            << "    \"q\": " << hg.q << ",\n"
            << "    \"n\": " << n << ",\n"
            << "    \"s\": " << hg.s << ",\n"
            << "    \"N_active\": " << hg.N_active << ",\n"
            << "    \"N\": " << hg.N_total << ",\n"
            << "    \"M\": " << hg.M << ",\n"
            << "    \"nnz\": " << hg.d_off[hg.N_active] << ",\n"
            << "    \"certified_ub\": " << cert.certified_ub << ",\n"
            << "    \"B\": " << cert.B << ",\n"
            << "    \"sum_a\": " << cert.sum_a << ",\n"
            << "    \"exact_ratio\": " << std::setprecision(6) << cert.exact_ratio << ",\n"
            << "    \"cert_file\": \"" << cert_path << "\",\n"
            << "    \"elapsed_s\": " << std::setprecision(2) << cert.elapsed_s << "\n"
            << "  }";
        json_buf += oss.str();
    }
    json_buf += "\n]\n";

    jf.open(out_json);
    jf << json_buf;
    jf.close();
    std::cout << "Saved exact integer certified dual bounds to " << out_json << "\n";
    return 0;
}
