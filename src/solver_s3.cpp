#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <vector>
#include <omp.h>

namespace fs = std::filesystem;

#ifdef HYPERDEL_SUB32
using SubId = uint32_t;
static constexpr int MAX_N_S3 = 20;
static constexpr uint32_t MAX_M_S3 = 262144u;
#else
using SubId = uint16_t;
static constexpr int MAX_N_S3 = 19;
static constexpr uint32_t MAX_M_S3 = 65536u;
#endif

static inline uint32_t del1(uint32_t x, int p) {
    return ((x >> (p + 1)) << p) | (x & ((1u << p) - 1u));
}

static inline uint32_t reverse_bits_n(uint32_t x, int n) {
    uint32_t r = 0;
    for (int i = 0; i < n; ++i) {
        r = (r << 1) | ((x >> i) & 1u);
    }
    return r;
}

static std::string to_bin(uint32_t x, int n) {
    std::string s(n, '0');
    for (int i = 0; i < n; ++i) {
        if ((x >> (n - 1 - i)) & 1u) s[i] = '1';
    }
    return s;
}

struct HyperGraph {
    int n = 0;
    uint32_t N = 0;
    uint32_t M = 0;
    bool has_wt = false;
    bool folded_wt = false;

    std::vector<uint8_t> wt;
    std::vector<uint16_t> d3_size;
    std::vector<uint32_t> deg;

    std::vector<uint32_t> d3_off;
    std::vector<SubId> d3_data;

    std::vector<uint32_t> inv_off;
    std::vector<uint32_t> inv_data;

    inline const SubId* d3_begin(uint32_t u) const { return d3_data.data() + d3_off[u]; }
    inline const SubId* d3_end(uint32_t u) const { return d3_data.data() + d3_off[u + 1]; }
    inline const uint32_t* inv_begin(SubId y) const { return inv_data.data() + inv_off[y]; }
    inline const uint32_t* inv_end(SubId y) const { return inv_data.data() + inv_off[y + 1]; }

    inline bool are_adj(uint32_t u, uint32_t v) const {
        if (u == v) return false;
        const SubId* a = d3_begin(u);
        const SubId* a_end = d3_end(u);
        const SubId* b = d3_begin(v);
        const SubId* b_end = d3_end(v);
        while (a < a_end && b < b_end) {
            if (*a == *b) return true;
            if (*a < *b) ++a;
            else ++b;
        }
        return false;
    }

    void build_inv_and_deg(int threads) {
        assert(M > 0 && M <= MAX_M_S3);
        std::vector<uint32_t> inv_cnt(M, 0);
        for (uint32_t x = 0; x < N; ++x) {
            for (const SubId* it = d3_begin(x); it != d3_end(x); ++it) {
                inv_cnt[*it]++;
            }
        }
        inv_off.resize(M + 1);
        inv_off[0] = 0;
        for (uint32_t y = 0; y < M; ++y) {
            inv_off[y + 1] = inv_off[y] + inv_cnt[y];
        }
        inv_data.resize(inv_off[M]);
        std::vector<uint32_t> cur(inv_off.begin(), inv_off.begin() + M);
        for (uint32_t x = 0; x < N; ++x) {
            for (const SubId* it = d3_begin(x); it != d3_end(x); ++it) {
                inv_data[cur[*it]++] = x;
            }
        }

        deg.assign(N, 0);
        #pragma omp parallel num_threads(threads)
        {
            std::vector<uint32_t> seen(N, 0);
            uint32_t stamp = 1;
            #pragma omp for schedule(dynamic, 256)
            for (uint32_t x = 0; x < N; ++x) {
                stamp++;
                if (stamp == 0) { std::fill(seen.begin(), seen.end(), 0); stamp = 1; }
                seen[x] = stamp;
                uint32_t d = 0;
                for (const SubId* it = d3_begin(x); it != d3_end(x); ++it) {
                    const uint32_t* ib = inv_begin(*it);
                    const uint32_t* ie = inv_end(*it);
                    for (const uint32_t* p = ib; p != ie; ++p) {
                        uint32_t u = *p;
                        if (seen[u] != stamp) {
                            seen[u] = stamp;
                            d++;
                        }
                    }
                }
                deg[x] = d;
            }
        }
    }
};

static inline void compute_d3(uint32_t x, int n, std::vector<SubId>& out) {
    out.clear();
    for (int k = 2; k < n; ++k) {
        uint32_t x1 = del1(x, k);
        for (int j = 1; j < k; ++j) {
            uint32_t x2 = del1(x1, j);
            for (int i = 0; i < j; ++i) {
                out.push_back(static_cast<SubId>(del1(x2, i)));
            }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

static HyperGraph build_full_hypergraph(int n, int threads) {
    assert(n >= 6 && n <= MAX_N_S3);
    auto t0 = std::chrono::steady_clock::now();

    HyperGraph g;
    g.n = n;
    g.N = 1u << n;
    g.M = 1u << (n - 3);
    g.has_wt = true;
    g.folded_wt = false;

    g.wt.resize(g.N);
    g.d3_size.resize(g.N);
    std::vector<std::vector<SubId>> d3_tmp(g.N);
    const size_t res_cap = std::min<size_t>(
        static_cast<size_t>(n) * (n - 1) * (n - 2) / 6, 160);

    #pragma omp parallel for num_threads(threads) schedule(dynamic, 512)
    for (uint32_t x = 0; x < g.N; ++x) {
        g.wt[x] = static_cast<uint8_t>(__builtin_popcount(x));
        d3_tmp[x].reserve(res_cap);
        compute_d3(x, n, d3_tmp[x]);
        g.d3_size[x] = static_cast<uint16_t>(d3_tmp[x].size());
    }

    g.d3_off.resize(g.N + 1);
    g.d3_off[0] = 0;
    for (uint32_t x = 0; x < g.N; ++x) g.d3_off[x + 1] = g.d3_off[x] + g.d3_size[x];
    g.d3_data.resize(g.d3_off[g.N]);
    for (uint32_t x = 0; x < g.N; ++x) {
        std::memcpy(g.d3_data.data() + g.d3_off[x], d3_tmp[x].data(), g.d3_size[x] * sizeof(SubId));
    }
    std::vector<std::vector<SubId>>().swap(d3_tmp);

    g.build_inv_and_deg(threads);

    // Mandatory Levenshtein s=3 supersequence assertion
    const uint32_t expected_super =
        1u + static_cast<uint32_t>(n) +
        static_cast<uint32_t>(n) * (n - 1) / 2 +
        static_cast<uint32_t>(n) * (n - 1) * (n - 2) / 6;
    for (uint32_t y = 0; y < g.M; ++y) {
        uint32_t cnt = g.inv_off[y + 1] - g.inv_off[y];
        if (cnt != expected_super) {
            std::cerr << "ASSERTION FAILED: inv_size(" << y << ")=" << cnt
                      << " != " << expected_super << "\n";
            std::exit(1);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    uint32_t min_deg = *std::min_element(g.deg.begin(), g.deg.end());
    uint32_t max_deg = *std::max_element(g.deg.begin(), g.deg.end());
    uint64_t sum_deg = std::accumulate(g.deg.begin(), g.deg.end(), uint64_t{0});
    std::cout << std::fixed << std::setprecision(2)
              << "[Full HyperGraph s=3] n=" << n << " |V|=" << g.N << " |Y|=" << g.M
              << " |E|=" << (sum_deg / 2)
              << " deg(min/avg/max)=" << min_deg << "/" << (static_cast<double>(sum_deg) / g.N)
              << "/" << max_deg << " build=" << dt << "s\n" << std::flush;
    return g;
}

static HyperGraph build_comp_quotient(int n, int threads, std::vector<uint32_t>& orig_x) {
    assert(n >= 6 && n <= MAX_N_S3);
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t half_N = 1u << (n - 1);
    const uint32_t ymask = (1u << (n - 3)) - 1u;

    std::vector<uint8_t> keep(half_N, 0);
    std::vector<std::vector<SubId>> cy_tmp(half_N);
    const size_t res_cap = std::min<size_t>(
        static_cast<size_t>(n) * (n - 1) * (n - 2) / 6, 160);

    #pragma omp parallel for num_threads(threads) schedule(dynamic, 512)
    for (uint32_t x = 0; x < half_N; ++x) {
        auto& cy = cy_tmp[x];
        cy.reserve(res_cap);
        compute_d3(x, n, cy);
        for (SubId& y : cy) {
            SubId yc = static_cast<SubId>(y ^ ymask);
            if (yc < y) y = yc;
        }
        std::sort(cy.begin(), cy.end());
        bool dup = false;
        for (size_t i = 1; i < cy.size(); ++i) {
            if (cy[i] == cy[i - 1]) { dup = true; break; }
        }
        if (!dup) keep[x] = 1;
        else std::vector<SubId>().swap(cy);
    }

    HyperGraph h;
    h.n = n;
    h.M = 1u << (n - 4);
    h.has_wt = true;
    h.folded_wt = true;
    orig_x.clear();

    uint32_t total_d3 = 0;
    for (uint32_t x = 0; x < half_N; ++x) {
        if (!keep[x]) continue;
        orig_x.push_back(x);
        uint8_t w = static_cast<uint8_t>(__builtin_popcount(x));
        h.wt.push_back(std::min<uint8_t>(w, static_cast<uint8_t>(n - w)));
        uint16_t sz = static_cast<uint16_t>(cy_tmp[x].size());
        h.d3_size.push_back(sz);
        h.d3_off.push_back(total_d3);
        total_d3 += sz;
    }
    h.N = static_cast<uint32_t>(orig_x.size());
    h.d3_off.push_back(total_d3);
    h.d3_data.resize(total_d3);
    for (uint32_t oid = 0; oid < h.N; ++oid) {
        uint32_t x = orig_x[oid];
        std::memcpy(h.d3_data.data() + h.d3_off[oid], cy_tmp[x].data(), h.d3_size[oid] * sizeof(SubId));
    }
    std::vector<std::vector<SubId>>().swap(cy_tmp);

    if (h.N > 0) h.build_inv_and_deg(threads);
    auto t1 = std::chrono::steady_clock::now();
    uint64_t sum_deg = std::accumulate(h.deg.begin(), h.deg.end(), uint64_t{0});
    std::cout << std::fixed << std::setprecision(2)
              << "[SYM_COMP Quotient s=3] n=" << n << " |V_H|=" << h.N << " |Y_H|=" << h.M
              << " |E_H|=" << (sum_deg / 2)
              << " build=" << std::chrono::duration<double>(t1 - t0).count() << "s\n" << std::flush;
    return h;
}

static HyperGraph build_v4_quotient(int n, int threads, std::vector<std::vector<uint32_t>>& orbit_members) {
    assert(n >= 6 && n <= MAX_N_S3);
    auto t0 = std::chrono::steady_clock::now();
    const uint32_t full_N = 1u << n;
    const uint32_t xmask = full_N - 1u;
    const uint32_t M_full = 1u << (n - 3);
    const uint32_t ymask = M_full - 1u;

    std::vector<uint32_t> cand_x;
    cand_x.reserve(full_N / 4);
    for (uint32_t x = 0; x < full_N; ++x) {
        uint32_t cx = x ^ xmask;
        uint32_t rx = reverse_bits_n(x, n);
        uint32_t crx = rx ^ xmask;
        if (x < cx && x < rx && x < crx && cx != rx && cx != crx) {
            cand_x.push_back(x);
        }
    }

    const uint32_t C = static_cast<uint32_t>(cand_x.size());
    std::vector<uint8_t> keep(C, 0);
    std::vector<std::vector<SubId>> vy_tmp(C);

    #pragma omp parallel num_threads(threads)
    {
        std::vector<SubId> s0, s1, s2, s3, merged;
        #pragma omp for schedule(dynamic, 256)
        for (uint32_t idx = 0; idx < C; ++idx) {
            uint32_t x0 = cand_x[idx];
            uint32_t x1 = x0 ^ xmask;
            uint32_t x2 = reverse_bits_n(x0, n);
            uint32_t x3 = x2 ^ xmask;

            compute_d3(x0, n, s0);
            compute_d3(x1, n, s1);
            compute_d3(x2, n, s2);
            compute_d3(x3, n, s3);

            merged.clear();
            merged.reserve(s0.size() * 4);
            merged.insert(merged.end(), s0.begin(), s0.end());
            merged.insert(merged.end(), s1.begin(), s1.end());
            merged.insert(merged.end(), s2.begin(), s2.end());
            merged.insert(merged.end(), s3.begin(), s3.end());
            std::sort(merged.begin(), merged.end());
            merged.erase(std::unique(merged.begin(), merged.end()), merged.end());
            if (merged.size() != s0.size() * 4) continue;

            // Canonicalize s0 under V4 in Y
            auto& vy = vy_tmp[idx];
            vy.resize(s0.size());
            for (size_t i = 0; i < s0.size(); ++i) {
                uint32_t y = s0[i];
                uint32_t cy = y ^ ymask;
                uint32_t ry = reverse_bits_n(y, n - 3);
                uint32_t cry = ry ^ ymask;
                vy[i] = static_cast<SubId>(std::min({y, cy, ry, cry}));
            }
            std::sort(vy.begin(), vy.end());
            vy.erase(std::unique(vy.begin(), vy.end()), vy.end());
            if (vy.size() != s0.size()) continue;
            keep[idx] = 1;
        }
    }

    std::vector<int32_t> y_remap(M_full, -1);
    uint32_t M_Q = 0;
    for (uint32_t idx = 0; idx < C; ++idx) {
        if (!keep[idx]) continue;
        for (SubId& y : vy_tmp[idx]) {
            if (y_remap[y] == -1) y_remap[y] = static_cast<int32_t>(M_Q++);
            y = static_cast<SubId>(y_remap[y]);
        }
        std::sort(vy_tmp[idx].begin(), vy_tmp[idx].end());
    }
    assert(M_Q <= MAX_M_S3);

    HyperGraph q;
    q.n = n;
    q.M = M_Q;
    q.has_wt = true;
    q.folded_wt = true;
    orbit_members.clear();

    uint32_t total_d3 = 0;
    for (uint32_t idx = 0; idx < C; ++idx) {
        if (!keep[idx]) continue;
        uint32_t x0 = cand_x[idx];
        uint32_t x1 = x0 ^ xmask;
        uint32_t x2 = reverse_bits_n(x0, n);
        uint32_t x3 = x2 ^ xmask;
        orbit_members.push_back({x0, x1, x2, x3});

        uint8_t w = static_cast<uint8_t>(__builtin_popcount(x0));
        q.wt.push_back(std::min<uint8_t>(w, static_cast<uint8_t>(n - w)));
        uint16_t sz = static_cast<uint16_t>(vy_tmp[idx].size());
        q.d3_size.push_back(sz);
        q.d3_off.push_back(total_d3);
        total_d3 += sz;
    }
    q.N = static_cast<uint32_t>(orbit_members.size());
    q.d3_off.push_back(total_d3);
    q.d3_data.resize(total_d3);
    uint32_t oid = 0;
    for (uint32_t idx = 0; idx < C; ++idx) {
        if (!keep[idx]) continue;
        std::memcpy(q.d3_data.data() + q.d3_off[oid], vy_tmp[idx].data(), q.d3_size[oid] * sizeof(SubId));
        oid++;
    }
    std::vector<std::vector<SubId>>().swap(vy_tmp);

    if (q.N > 0) q.build_inv_and_deg(threads);
    auto t1 = std::chrono::steady_clock::now();
    uint64_t sum_deg = std::accumulate(q.deg.begin(), q.deg.end(), uint64_t{0});
    std::cout << std::fixed << std::setprecision(2)
              << "[SYM_V4 Quotient s=3] n=" << n << " |V_Q|=" << q.N << " |Y_Q|=" << q.M
              << " |E_Q|=" << (sum_deg / 2)
              << " build=" << std::chrono::duration<double>(t1 - t0).count() << "s\n" << std::flush;
    return q;
}

// ============================================================================
// ExactSubMISSolver (Tomita BBMC up to 512, built via head[M] linked buckets)
// ============================================================================
struct ExactSubMISSolver {
    static constexpr int MAX_V = 512;
    static constexpr int WORDS = MAX_V / 64;

    struct BitSet {
        uint64_t w[WORDS]{};
        inline void clear() { std::memset(w, 0, sizeof(w)); }
        inline void set(int i) { w[i >> 6] |= (1ULL << (i & 63)); }
        inline void reset(int i) { w[i >> 6] &= ~(1ULL << (i & 63)); }
        inline bool empty(int num_w) const {
            uint64_t acc = 0;
            for (int i = 0; i < num_w; ++i) acc |= w[i];
            return acc == 0;
        }
        inline int first_bit(int num_w) const {
            for (int i = 0; i < num_w; ++i) {
                if (w[i]) return (i << 6) + __builtin_ctzll(w[i]);
            }
            return -1;
        }
    };

    int m_n = 0;
    int m_nw = 0;
    std::vector<uint32_t> orig_v;
    std::vector<BitSet> comp_bits;

    std::vector<int32_t> head;
    std::vector<SubId> touched_y;
    std::vector<int32_t> node_next;
    std::vector<uint16_t> node_idx;

    uint64_t nodes_visited = 0;
    uint64_t max_nodes = 100000;
    bool hit_limit = false;

    int best_size = 0;
    bool found = false;
    std::vector<int> cur_idx;
    std::vector<int> best_idx;

    struct Frame {
        std::vector<int> order_v;
        std::vector<int> order_c;
    };
    std::vector<Frame> frames;

    void init_buckets(uint32_t M) {
        if (head.size() < M) head.assign(M, -1);
    }

    void build_induced_adj(const HyperGraph& g, const std::vector<uint32_t>& F,
                           std::vector<BitSet>& adj_out) {
        init_buckets(g.M);
        const int sz = static_cast<int>(F.size());
        adj_out.assign(sz, BitSet{});
        touched_y.clear();
        node_next.clear();
        node_idx.clear();

        for (int i = 0; i < sz; ++i) {
            uint32_t u = F[i];
            for (const SubId* it = g.d3_begin(u); it != g.d3_end(u); ++it) {
                SubId y = *it;
                int32_t h = head[y];
                if (h == -1) touched_y.push_back(y);
                for (int32_t e = h; e != -1; e = node_next[e]) {
                    int j = node_idx[e];
                    adj_out[i].set(j);
                    adj_out[j].set(i);
                }
                int32_t new_e = static_cast<int32_t>(node_next.size());
                node_next.push_back(h);
                node_idx.push_back(static_cast<uint16_t>(i));
                head[y] = new_e;
            }
        }
        for (SubId y : touched_y) head[y] = -1;
    }

    bool solve(const HyperGraph& g,
               const std::vector<uint32_t>& F_in,
               int target_min,
               uint64_t node_limit,
               std::vector<uint32_t>& out_S,
               std::mt19937_64* rng = nullptr) {
        out_S.clear();
        if (F_in.empty()) return false;

        std::vector<uint32_t> F = F_in;
        if (F.size() > MAX_V) {
            std::sort(F.begin(), F.end(), [&](uint32_t a, uint32_t b) {
                if (g.deg[a] != g.deg[b]) return g.deg[a] < g.deg[b];
                return g.d3_size[a] < g.d3_size[b];
            });
            F.resize(MAX_V);
        }

        m_n = static_cast<int>(F.size());
        m_nw = (m_n + 63) / 64;

        std::vector<BitSet> raw_adj;
        build_induced_adj(g, F, raw_adj);

        std::vector<int> comp_deg(m_n, 0);
        for (int i = 0; i < m_n; ++i) {
            int adj_d = 0;
            for (int w = 0; w < m_nw; ++w) adj_d += __builtin_popcountll(raw_adj[i].w[w]);
            comp_deg[i] = (m_n - 1) - adj_d;
        }

        std::vector<int> perm(m_n);
        std::iota(perm.begin(), perm.end(), 0);
        std::vector<uint32_t> tie_noise(m_n, 0);
        if (rng) {
            for (int i = 0; i < m_n; ++i) tie_noise[i] = static_cast<uint32_t>((*rng)() & 7ULL);
        }
        std::sort(perm.begin(), perm.end(), [&](int a, int b) {
            if (comp_deg[a] != comp_deg[b]) return comp_deg[a] > comp_deg[b];
            if (tie_noise[a] != tie_noise[b]) return tie_noise[a] < tie_noise[b];
            return g.deg[F[a]] < g.deg[F[b]];
        });

        orig_v.resize(m_n);
        for (int i = 0; i < m_n; ++i) orig_v[i] = F[perm[i]];

        comp_bits.assign(m_n, BitSet{});
        for (int i = 0; i < m_n; ++i) {
            int pi = perm[i];
            for (int j = i + 1; j < m_n; ++j) {
                int pj = perm[j];
                if (!((raw_adj[pi].w[pj >> 6] >> (pj & 63)) & 1ULL)) {
                    comp_bits[i].set(j);
                    comp_bits[j].set(i);
                }
            }
        }

        nodes_visited = 0;
        max_nodes = node_limit;
        hit_limit = false;
        found = false;
        cur_idx.clear();
        best_idx.clear();
        best_size = (target_min <= 0) ? 0 : (target_min - 1);

        if (frames.size() < static_cast<size_t>(m_n + 2)) frames.resize(m_n + 2);

        BitSet P;
        P.clear();
        for (int i = 0; i < m_n; ++i) P.set(i);
        expand(0, P);

        if (!found) return false;
        out_S.reserve(best_idx.size());
        for (int idx : best_idx) out_S.push_back(orig_v[idx]);
        for (size_t i = 0; i < out_S.size(); ++i) {
            for (size_t j = i + 1; j < out_S.size(); ++j) {
                assert(!g.are_adj(out_S[i], out_S[j]));
            }
        }
        return true;
    }

private:
    void expand(int depth, BitSet P) {
        if (nodes_visited >= max_nodes) { hit_limit = true; return; }
        nodes_visited++;

        if (P.empty(m_nw)) {
            if (depth > best_size) {
                best_size = depth;
                best_idx = cur_idx;
                found = true;
            }
            return;
        }

        Frame& fr = frames[depth];
        fr.order_v.clear();
        fr.order_c.clear();

        BitSet U = P;
        int color = 0;
        while (!U.empty(m_nw)) {
            color++;
            BitSet Q = U;
            while (true) {
                int v = Q.first_bit(m_nw);
                if (v < 0) break;
                U.reset(v);
                Q.reset(v);
                for (int w = 0; w < m_nw; ++w) Q.w[w] &= ~comp_bits[v].w[w];
                fr.order_v.push_back(v);
                fr.order_c.push_back(color);
            }
        }

        for (int i = static_cast<int>(fr.order_v.size()) - 1; i >= 0; --i) {
            if (hit_limit) return;
            if (depth + fr.order_c[i] <= best_size) break;

            int v = fr.order_v[i];
            P.reset(v);
            BitSet P_next;
            for (int w = 0; w < m_nw; ++w) P_next.w[w] = P.w[w] & comp_bits[v].w[w];
            cur_idx.push_back(v);
            expand(depth + 1, P_next);
            cur_idx.pop_back();
        }
    }
};

// ============================================================================
// GlobalPool with Exact Hypergraph Verifier
// ============================================================================
struct Solution {
    std::vector<uint32_t> codewords;
    uint64_t vol = 0;
};

struct GlobalPool {
    const HyperGraph& g;
    std::string out_dir;
    std::chrono::steady_clock::time_point t_start;
    size_t orbit_mult = 1;
    std::atomic<size_t>* ext_best = nullptr;
    std::mutex mtx;

    size_t best_size = 0;
    std::atomic<size_t> best_size_atomic{0};
    uint64_t best_vol = std::numeric_limits<uint64_t>::max();
    std::vector<Solution> elites;
    static constexpr size_t MAX_ELITES = 64;

    GlobalPool(const HyperGraph& graph, const std::string& dir, std::chrono::steady_clock::time_point ts,
               size_t mult = 1, std::atomic<size_t>* global_best = nullptr)
        : g(graph), out_dir(dir), t_start(ts), orbit_mult(mult), ext_best(global_best) {}

    bool verify_hyper_is(const std::vector<uint32_t>& S) const {
        std::vector<uint8_t> used(g.M, 0);
        for (uint32_t u : S) {
            if (u >= g.N) return false;
            for (const SubId* it = g.d3_begin(u); it != g.d3_end(u); ++it) {
                if (used[*it]) return false;
                used[*it] = 1;
            }
        }
        return true;
    }

    void submit(std::vector<uint32_t> S, int worker_id, const char* tag, bool write_files = true) {
        if (S.empty()) return;
        std::sort(S.begin(), S.end());
        S.erase(std::unique(S.begin(), S.end()), S.end());
        assert(verify_hyper_is(S));

        uint64_t vol = 0;
        for (uint32_t u : S) vol += g.d3_size[u];

        std::lock_guard<std::mutex> lk(mtx);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

        bool new_best_size = S.size() > best_size;
        bool new_best_vol = (S.size() == best_size && vol < best_vol);

        if (new_best_size || new_best_vol) {
            best_size = S.size();
            best_vol = vol;
            if (new_best_size) best_size_atomic.store(best_size, std::memory_order_relaxed);
            if (write_files) {
                bool log_line = new_best_size;
                if (ext_best != nullptr && new_best_size) {
                    size_t prev = ext_best->load(std::memory_order_relaxed);
                    log_line = false;
                    while (S.size() > prev) {
                        if (ext_best->compare_exchange_weak(prev, S.size(), std::memory_order_relaxed)) {
                            log_line = true;
                            break;
                        }
                    }
                }
                write_best_unlocked(S, vol, dt, worker_id, tag, log_line);
            } else if (ext_best != nullptr && new_best_size) {
                size_t full_sz = S.size() * orbit_mult;
                size_t prev = ext_best->load(std::memory_order_relaxed);
                bool improved = false;
                while (full_sz > prev) {
                    if (ext_best->compare_exchange_weak(prev, full_sz, std::memory_order_relaxed)) {
                        improved = true;
                        break;
                    }
                }
                if (improved) {
                    std::cout << std::fixed << std::setprecision(2)
                              << "[NEW BEST] t=" << dt << "s n=" << g.n << " s=3 size=" << full_sz
                              << " total_d3=" << (vol * orbit_mult)
                              << " avg_d3=" << (static_cast<double>(vol) / S.size())
                              << " worker=" << worker_id << " (" << tag << ")\n" << std::flush;
                }
            }
        }

        if (elites.size() < MAX_ELITES || S.size() > elites.back().codewords.size() ||
            (S.size() == elites.back().codewords.size() && vol < elites.back().vol)) {
            for (const auto& e : elites) if (e.codewords == S) return;
            elites.push_back(Solution{std::move(S), vol});
            std::sort(elites.begin(), elites.end(), [](const Solution& a, const Solution& b) {
                if (a.codewords.size() != b.codewords.size()) return a.codewords.size() > b.codewords.size();
                return a.vol < b.vol;
            });
            if (elites.size() > MAX_ELITES) elites.resize(MAX_ELITES);
        }
    }

    bool sample_pair(std::mt19937_64& rng, std::vector<uint32_t>& A, std::vector<uint32_t>& B) {
        std::lock_guard<std::mutex> lk(mtx);
        if (elites.size() < 2) return false;
        size_t i = static_cast<size_t>(rng() % elites.size());
        size_t j = static_cast<size_t>(rng() % elites.size());
        if ((rng() & 1ULL) != 0) i = static_cast<size_t>(rng() % std::min<size_t>(elites.size(), 16));
        if (i == j) j = (i + 1) % elites.size();
        A = elites[i].codewords;
        B = elites[j].codewords;
        return true;
    }

    bool sample_elite(std::mt19937_64& rng, std::vector<uint32_t>& out) {
        std::lock_guard<std::mutex> lk(mtx);
        if (elites.empty()) return false;
        out = elites[rng() % elites.size()].codewords;
        return true;
    }

    void write_best_unlocked(const std::vector<uint32_t>& S, uint64_t vol, double dt,
                             int worker_id, const char* tag, bool print_always) {
        fs::create_directories(out_dir);
        std::string fname = out_dir + "/best_s3_n" + std::to_string(g.n) + "_size" + std::to_string(S.size()) + ".txt";
        std::string tmp = fname + ".tmp";
        {
            std::ofstream ofs(tmp);
            ofs << "# n=" << g.n << " s=3 size=" << S.size() << " total_d3_vol=" << vol
                << " time=" << std::fixed << std::setprecision(2) << dt << "s tag=" << tag << "\n";
            for (uint32_t u : S) ofs << to_bin(u, g.n) << "\n";
        }
        fs::rename(tmp, fname);

        std::string latest = out_dir + "/latest_s3_n" + std::to_string(g.n) + ".txt";
        std::string ltmp = latest + ".tmp";
        {
            std::ofstream ofs(ltmp);
            ofs << "# n=" << g.n << " s=3 size=" << S.size() << " total_d3_vol=" << vol
                << " time=" << std::fixed << std::setprecision(2) << dt << "s tag=" << tag << "\n";
            for (uint32_t u : S) ofs << to_bin(u, g.n) << "\n";
        }
        fs::rename(ltmp, latest);

        if (print_always) {
            std::cout << std::fixed << std::setprecision(2)
                      << "[NEW BEST] t=" << dt << "s n=" << g.n << " s=3 size=" << S.size()
                      << " total_d3=" << vol << " avg_d3=" << (static_cast<double>(vol) / S.size())
                      << " worker=" << worker_id << " (" << tag << ")\n" << std::flush;
        }
    }
};

// ============================================================================
// HyperWorker: O(1) Active-List BLS + Gated Deep-LNS + Seam-Stitch(c+4) + Konig
// ============================================================================
struct HyperWorker {
    const HyperGraph& g;
    uint32_t N;
    uint32_t M;
    int tid;
    int profile;
    std::mt19937_64 rng;

    std::vector<uint8_t> in_I;
    std::vector<uint32_t> I_list;
    std::vector<int32_t> pos_in_I;
    std::vector<uint16_t> tightness;
    std::vector<uint32_t> xor_nb;
    std::vector<int32_t> owner;

    std::vector<uint32_t> free_list, t1_list, t2_list;
    std::vector<int32_t> free_pos, t1_pos, t2_pos;

    std::vector<uint32_t> seen;
    uint32_t stamp = 1;

    std::vector<uint64_t> tabu_until;
    std::vector<uint32_t> freq;
    uint64_t step_cnt = 0;

    std::vector<float> lam;
    uint32_t lam_updates = 0;

    uint64_t lns_calls = 0;
    uint64_t lns_F_sum = 0;

    ExactSubMISSolver sub_mis;
    std::vector<std::vector<uint32_t>> one_tight;
    std::vector<uint16_t> link_w;

    HyperWorker(const HyperGraph& graph, int thread_id, uint64_t seed)
        : g(graph), N(graph.N), M(graph.M), tid(thread_id), profile(thread_id % 4), rng(seed),
          in_I(N, 0), pos_in_I(N, -1), tightness(N, 0), xor_nb(N, 0), owner(M, -1),
          free_pos(N, -1), t1_pos(N, -1), t2_pos(N, -1), seen(N, 0),
          tabu_until(N, 0), freq(N, 0) {
        free_list.reserve(N);
        for (uint32_t x = 0; x < N; ++x) {
            free_pos[x] = static_cast<int32_t>(x);
            free_list.push_back(x);
        }
        if (profile == 3) lam.assign(M, 1.0f);
    }

    static inline void list_add(std::vector<uint32_t>& lst, std::vector<int32_t>& pos, uint32_t v) {
        assert(pos[v] == -1);
        pos[v] = static_cast<int32_t>(lst.size());
        lst.push_back(v);
    }

    static inline void list_rem(std::vector<uint32_t>& lst, std::vector<int32_t>& pos, uint32_t v) {
        int32_t p = pos[v];
        assert(p >= 0);
        uint32_t last = lst.back();
        lst[p] = last;
        pos[last] = p;
        lst.pop_back();
        pos[v] = -1;
    }

    void reset_empty() {
        std::fill(in_I.begin(), in_I.end(), 0);
        I_list.clear();
        std::fill(pos_in_I.begin(), pos_in_I.end(), -1);
        std::fill(tightness.begin(), tightness.end(), 0);
        std::fill(xor_nb.begin(), xor_nb.end(), 0);
        std::fill(owner.begin(), owner.end(), -1);
        t1_list.clear(); std::fill(t1_pos.begin(), t1_pos.end(), -1);
        t2_list.clear(); std::fill(t2_pos.begin(), t2_pos.end(), -1);
        free_list.resize(N);
        for (uint32_t x = 0; x < N; ++x) {
            free_list[x] = x;
            free_pos[x] = static_cast<int32_t>(x);
        }
    }

    void add_v(uint32_t u) {
        assert(u < N && !in_I[u] && tightness[u] == 0);
        list_rem(free_list, free_pos, u);
        in_I[u] = 1;
        pos_in_I[u] = static_cast<int32_t>(I_list.size());
        I_list.push_back(u);

        for (const SubId* it = g.d3_begin(u); it != g.d3_end(u); ++it) {
            assert(owner[*it] == -1);
            owner[*it] = static_cast<int32_t>(u);
        }

        stamp++;
        if (stamp == 0) { std::fill(seen.begin(), seen.end(), 0); stamp = 1; }
        seen[u] = stamp;

        for (const SubId* it = g.d3_begin(u); it != g.d3_end(u); ++it) {
            const uint32_t* ib = g.inv_begin(*it);
            const uint32_t* ie = g.inv_end(*it);
            for (const uint32_t* p = ib; p != ie; ++p) {
                uint32_t x = *p;
                if (seen[x] == stamp) continue;
                seen[x] = stamp;
                uint16_t old_t = tightness[x];
                tightness[x] = old_t + 1;
                xor_nb[x] ^= u;
                if (old_t == 0) {
                    list_rem(free_list, free_pos, x);
                    list_add(t1_list, t1_pos, x);
                } else if (old_t == 1) {
                    list_rem(t1_list, t1_pos, x);
                    list_add(t2_list, t2_pos, x);
                } else if (old_t == 2) {
                    list_rem(t2_list, t2_pos, x);
                }
            }
        }
    }

    void rem_v(uint32_t u) {
        assert(u < N && in_I[u] && tightness[u] == 0);
        int32_t p = pos_in_I[u];
        uint32_t last = I_list.back();
        I_list[p] = last;
        pos_in_I[last] = p;
        I_list.pop_back();
        pos_in_I[u] = -1;
        in_I[u] = 0;
        list_add(free_list, free_pos, u);

        for (const SubId* it = g.d3_begin(u); it != g.d3_end(u); ++it) {
            assert(owner[*it] == static_cast<int32_t>(u));
            owner[*it] = -1;
        }

        stamp++;
        if (stamp == 0) { std::fill(seen.begin(), seen.end(), 0); stamp = 1; }
        seen[u] = stamp;

        for (const SubId* it = g.d3_begin(u); it != g.d3_end(u); ++it) {
            const uint32_t* ib = g.inv_begin(*it);
            const uint32_t* ie = g.inv_end(*it);
            for (const uint32_t* ptr = ib; ptr != ie; ++ptr) {
                uint32_t x = *ptr;
                if (seen[x] == stamp) continue;
                seen[x] = stamp;
                uint16_t old_t = tightness[x];
                assert(old_t >= 1);
                tightness[x] = old_t - 1;
                xor_nb[x] ^= u;
                if (old_t == 1) {
                    list_rem(t1_list, t1_pos, x);
                    list_add(free_list, free_pos, x);
                } else if (old_t == 2) {
                    list_rem(t2_list, t2_pos, x);
                    list_add(t1_list, t1_pos, x);
                } else if (old_t == 3) {
                    list_add(t2_list, t2_pos, x);
                }
            }
        }
    }

    void force_add_v(uint32_t v, uint64_t tabu_tenure = 0) {
        if (in_I[v]) return;
        std::vector<uint32_t> blockers;
        for (const SubId* it = g.d3_begin(v); it != g.d3_end(v); ++it) {
            int32_t u = owner[*it];
            if (u >= 0) blockers.push_back(static_cast<uint32_t>(u));
        }
        std::sort(blockers.begin(), blockers.end());
        blockers.erase(std::unique(blockers.begin(), blockers.end()), blockers.end());
        for (uint32_t u : blockers) {
            rem_v(u);
            if (tabu_tenure > 0) tabu_until[u] = step_cnt + tabu_tenure + (rng() % 10);
        }
        add_v(v);
        freq[v]++;
    }

    void load_set(const std::vector<uint32_t>& S) {
        reset_empty();
        for (uint32_t u : S) add_v(u);
    }

    inline double dual_cost(uint32_t v) const {
        double s = 0.0;
        for (const SubId* it = g.d3_begin(v); it != g.d3_end(v); ++it) s += lam[*it];
        return s;
    }

    void update_dual_weights() {
        if (profile != 3 || I_list.empty()) return;
        std::vector<uint32_t> blk_cnt(I_list.size(), 0);
        for (uint32_t v : t1_list) {
            blk_cnt[pos_in_I[xor_nb[v]]]++;
        }
        for (uint32_t v : t2_list) {
            int32_t b0 = -1, b1 = -1;
            for (const SubId* it = g.d3_begin(v); it != g.d3_end(v); ++it) {
                int32_t u = owner[*it];
                if (u >= 0) {
                    if (b0 == -1) b0 = u;
                    else if (u != b0) { b1 = u; break; }
                }
            }
            if (b0 >= 0) blk_cnt[pos_in_I[b0]]++;
            if (b1 >= 0) blk_cnt[pos_in_I[b1]]++;
        }
        for (size_t i = 0; i < I_list.size(); ++i) {
            if (blk_cnt[i] == 0) continue;
            float mult = 1.0f + 0.015f * static_cast<float>(std::min<uint32_t>(blk_cnt[i], 10));
            uint32_t u = I_list[i];
            for (const SubId* it = g.d3_begin(u); it != g.d3_end(u); ++it) {
                float nv = lam[*it] * mult;
                if (nv > 40.0f) nv = 40.0f;
                lam[*it] = nv;
            }
        }
        lam_updates++;
        if ((lam_updates & 7u) == 0) {
            double sum = 0.0;
            for (float v : lam) sum += v;
            float inv_mean = static_cast<float>(lam.size() / std::max(1.0, sum));
            for (float& v : lam) {
                v *= inv_mean;
                if (v < 0.1f) v = 0.1f;
                if (v > 40.0f) v = 40.0f;
            }
        }
    }

    void fill_free(bool use_freq = false) {
        std::vector<uint32_t> F_copy;
        std::vector<ExactSubMISSolver::BitSet> adj_F;

        while (!free_list.empty()) {
            size_t nf = free_list.size();
            if (nf <= 64 && !use_freq && profile != 3) {
                F_copy = free_list;
                std::vector<uint32_t> S;
                if (sub_mis.solve(g, F_copy, 0, 50000, S, &rng)) {
                    for (uint32_t v : S) { add_v(v); freq[v]++; }
                }
                if (free_list.empty()) break;
                nf = free_list.size();
            }

            uint32_t best_v = free_list[0];
            double best_cost = 1e18;

            if (nf <= 384) {
                F_copy = free_list;
                sub_mis.build_induced_adj(g, F_copy, adj_F);
                int nw = (static_cast<int>(nf) + 63) / 64;
                for (size_t i = 0; i < nf; ++i) {
                    uint32_t v = F_copy[i];
                    uint32_t fd = 0;
                    for (int w = 0; w < nw; ++w) fd += __builtin_popcountll(adj_F[i].w[w]);
                    double cost = 0.0;
                    if (profile <= 1) cost = fd * 1.0 + g.deg[v] * 0.002;
                    else if (profile == 2) cost = fd * 0.8 + g.d3_size[v] * 0.35 + g.deg[v] * 0.003;
                    else cost = fd * 0.5 + dual_cost(v) * 0.6;
                    if (use_freq) cost += std::min<uint32_t>(freq[v], 200) * 0.25;
                    cost += static_cast<double>(rng() % 1000) * 0.005;
                    if (cost < best_cost) { best_cost = cost; best_v = v; }
                }
            } else {
                size_t step = (nf > 2048) ? (nf / 1024) : 1;
                size_t off = (step > 1) ? (rng() % step) : 0;
                for (size_t i = off; i < nf; i += step) {
                    uint32_t v = free_list[i];
                    double cost = 0.0;
                    if (profile <= 1) cost = g.deg[v] * 0.05;
                    else if (profile == 2) cost = g.d3_size[v] * 0.6 + g.deg[v] * 0.02;
                    else cost = dual_cost(v) * 1.0 + g.deg[v] * 0.01;
                    if (use_freq) cost += std::min<uint32_t>(freq[v], 200) * 0.25;
                    cost += static_cast<double>(rng() % 1000) * 0.005;
                    if (cost < best_cost) { best_cost = cost; best_v = v; }
                }
            }
            add_v(best_v);
            freq[best_v]++;
        }
    }

    bool try_1_2_swaps() {
        if (t1_list.size() < 2) return false;
        one_tight.assign(I_list.size(), {});
        for (uint32_t v : t1_list) {
            one_tight[pos_in_I[xor_nb[v]]].push_back(v);
        }
        std::vector<size_t> order(I_list.size());
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);

        std::vector<uint32_t> S;
        for (size_t idx : order) {
            const auto& cs = one_tight[idx];
            if (cs.size() < 2) continue;
            if (cs.size() == 2) {
                if (!g.are_adj(cs[0], cs[1])) {
                    uint32_t u = I_list[idx], v0 = cs[0], v1 = cs[1];
                    rem_v(u);
                    add_v(v0); freq[v0]++;
                    add_v(v1); freq[v1]++;
                    fill_free();
                    return true;
                }
            } else {
                if (sub_mis.solve(g, cs, 2, 20000, S, &rng)) {
                    uint32_t u = I_list[idx];
                    rem_v(u);
                    for (uint32_t v : S) { add_v(v); freq[v]++; }
                    fill_free();
                    return true;
                }
            }
        }
        return false;
    }

    bool try_2_3_swaps() {
        const size_t K = I_list.size();
        if (K < 2 || t2_list.empty()) return false;

        one_tight.assign(K, {});
        for (uint32_t v : t1_list) {
            one_tight[pos_in_I[xor_nb[v]]].push_back(v);
        }

        struct PairEntry { uint32_t key; uint32_t v; };
        std::vector<PairEntry> entries;
        entries.reserve(t2_list.size());

        for (uint32_t v : t2_list) {
            int32_t u0 = -1, u1 = -1;
            for (const SubId* it = g.d3_begin(v); it != g.d3_end(v); ++it) {
                int32_t u = owner[*it];
                if (u >= 0) {
                    if (u0 == -1) u0 = u;
                    else if (u != u0) { u1 = u; break; }
                }
            }
            assert(u0 >= 0 && u1 >= 0);
            uint32_t p0 = static_cast<uint32_t>(pos_in_I[u0]);
            uint32_t p1 = static_cast<uint32_t>(pos_in_I[u1]);
            uint32_t lo = std::min(p0, p1), hi = std::max(p0, p1);
            entries.push_back(PairEntry{(lo << 16) | hi, v});
        }

        std::sort(entries.begin(), entries.end(), [](const PairEntry& a, const PairEntry& b) {
            return a.key < b.key;
        });

        struct Span { uint32_t p1, p2; size_t beg, end; };
        std::vector<Span> spans;
        for (size_t i = 0; i < entries.size();) {
            size_t j = i + 1;
            while (j < entries.size() && entries[j].key == entries[i].key) j++;
            spans.push_back(Span{entries[i].key >> 16, entries[i].key & 0xFFFFu, i, j});
            i = j;
        }
        std::shuffle(spans.begin(), spans.end(), rng);

        std::vector<uint32_t> F, S;
        for (const auto& sp : spans) {
            size_t cand_total = one_tight[sp.p1].size() + one_tight[sp.p2].size() + (sp.end - sp.beg);
            if (cand_total < 3) continue;
            F.clear();
            F.reserve(cand_total);
            F.insert(F.end(), one_tight[sp.p1].begin(), one_tight[sp.p1].end());
            F.insert(F.end(), one_tight[sp.p2].begin(), one_tight[sp.p2].end());
            for (size_t idx = sp.beg; idx < sp.end; ++idx) F.push_back(entries[idx].v);

            if (sub_mis.solve(g, F, 3, 20000, S, &rng)) {
                uint32_t u1 = I_list[sp.p1], u2 = I_list[sp.p2];
                rem_v(u1);
                rem_v(u2);
                for (uint32_t v : S) { add_v(v); freq[v]++; }
                fill_free();
                return true;
            }
        }
        return false;
    }

    void descent() {
        fill_free();
        while (true) {
            if (try_1_2_swaps()) continue;
            if (try_2_3_swaps()) continue;
            break;
        }
    }

    bool plateau_walk(int max_steps) {
        const size_t start_K = I_list.size();
        for (int s = 0; s < max_steps; ++s) {
            step_cnt++;
            if (t1_list.empty()) break;

            uint32_t best_nt = N;
            double best_nt_sc = 1e18;
            uint32_t best_tab = N;
            uint64_t best_tab_t = std::numeric_limits<uint64_t>::max();

            for (uint32_t v : t1_list) {
                if (tabu_until[v] <= step_cnt) {
                    double sc = 0.0;
                    if (profile <= 1) sc = freq[v] * 0.5 + g.deg[v] * 0.002;
                    else if (profile == 2) sc = freq[v] * 0.4 + g.d3_size[v] * 0.2 + g.deg[v] * 0.002;
                    else sc = freq[v] * 0.4 + dual_cost(v) * 0.5;
                    sc += static_cast<double>(rng() % 100) * 0.02;
                    if (sc < best_nt_sc) { best_nt_sc = sc; best_nt = v; }
                } else if (tabu_until[v] < best_tab_t) {
                    best_tab_t = tabu_until[v];
                    best_tab = v;
                }
            }

            uint32_t pick = (best_nt < N) ? best_nt : best_tab;
            uint32_t u = xor_nb[pick];
            rem_v(u);
            add_v(pick);
            freq[pick]++;
            tabu_until[u] = step_cnt + 7 + (rng() % 10);

            if (!free_list.empty()) {
                descent();
                if (I_list.size() > start_K) return true;
            }
            if ((s & 3) == 3) {
                if (try_1_2_swaps()) {
                    descent();
                    if (I_list.size() > start_K) return true;
                }
            }
        }
        return false;
    }

    bool deep_lns(int rounds, int min_m, int max_m) {
        const size_t K = I_list.size();
        if (K < 4) return false;

        link_w.assign(K * K, 0);
        for (uint32_t v : t2_list) {
            int32_t u0 = -1, u1 = -1;
            for (const SubId* it = g.d3_begin(v); it != g.d3_end(v); ++it) {
                int32_t u = owner[*it];
                if (u >= 0) {
                    if (u0 == -1) u0 = u;
                    else if (u != u0) { u1 = u; break; }
                }
            }
            size_t p0 = pos_in_I[u0], p1 = pos_in_I[u1];
            link_w[p0 * K + p1]++;
            link_w[p1 * K + p0]++;
        }

        std::vector<uint32_t> cluster, F, S;
        std::vector<uint8_t> in_cl(K, 0);
        std::vector<uint32_t> cl_score(K, 0);

        for (int r = 0; r < rounds; ++r) {
            cluster.clear();
            int mode = (g.has_wt && (rng() % 3 == 0)) ? 1 : 0;

            if (mode == 1) {
                int max_w_val = g.folded_wt ? (g.n / 2) : g.n;
                int w_width = 2 + static_cast<int>(rng() % 3);
                int max_lo = std::max(0, max_w_val - w_width + 1);
                int w_lo = static_cast<int>(rng() % (max_lo + 1));
                int w_hi = w_lo + w_width - 1;
                for (uint32_t u : I_list) {
                    if (g.wt[u] >= w_lo && g.wt[u] <= w_hi) cluster.push_back(u);
                }
                if (cluster.size() < 3 || static_cast<int>(cluster.size()) > max_m || cluster.size() >= K) {
                    cluster.clear();
                    mode = 0;
                }
            }

            if (mode == 0) {
                int upper_m = std::min<int>(max_m, static_cast<int>(K - 1));
                int lower_m = std::min(min_m, upper_m);
                if (upper_m < 3) continue;
                int m = lower_m + static_cast<int>(rng() % (upper_m - lower_m + 1));
                if (m < 3) m = 3;

                std::fill(in_cl.begin(), in_cl.end(), 0);
                std::fill(cl_score.begin(), cl_score.end(), 0);
                int p0 = static_cast<int>(rng() % K);
                in_cl[p0] = 1;
                cluster.push_back(I_list[p0]);
                for (size_t j = 0; j < K; ++j) if (!in_cl[j]) cl_score[j] = link_w[p0 * K + j];

                while (static_cast<int>(cluster.size()) < m) {
                    int best_p = -1, best_sc = -1;
                    for (size_t j = 0; j < K; ++j) {
                        if (in_cl[j]) continue;
                        int sc = static_cast<int>(cl_score[j]) + static_cast<int>(rng() % 3);
                        if (sc > best_sc) { best_sc = sc; best_p = static_cast<int>(j); }
                    }
                    if (best_p < 0) break;
                    in_cl[best_p] = 1;
                    cluster.push_back(I_list[best_p]);
                    for (size_t j = 0; j < K; ++j) if (!in_cl[j]) cl_score[j] += link_w[best_p * K + j];
                }
            }

            int actual_m = static_cast<int>(cluster.size());
            if (actual_m < 3) continue;

            for (uint32_t u : cluster) rem_v(u);
            F = free_list;
            if (F.size() > 256) {
                for (uint32_t u : cluster) add_v(u);
                continue;
            }
            lns_calls++;
            lns_F_sum += F.size();

            if (sub_mis.solve(g, F, actual_m + 1, 25000, S, &rng)) {
                for (uint32_t v : S) { add_v(v); freq[v]++; }
                fill_free();
                return true;
            }
            for (uint32_t u : cluster) add_v(u);
        }
        return false;
    }

    void bls_search(int plateau_steps, int lns_rounds, int min_m, int max_m,
                    const std::atomic<size_t>* gate_best = nullptr) {
        descent();
        while (true) {
            if (plateau_walk(plateau_steps)) continue;
            bool allow_lns = (gate_best == nullptr) ||
                             (I_list.size() + 1 >= gate_best->load(std::memory_order_relaxed));
            if (allow_lns && lns_rounds > 0 && deep_lns(lns_rounds, min_m, max_m)) {
                descent();
                continue;
            }
            break;
        }
        update_dual_weights();
    }

    void bls_perturb(uint32_t stagnation) {
        const size_t K = I_list.size();
        if (K < 3) { fill_free(true); return; }

        size_t max_L = std::max<size_t>(4, K / 6);
        size_t L = 1 + (stagnation / 3);
        if (L > max_L) L = 1 + (rng() % max_L);

        if ((rng() % 10) < 7 && (!t2_list.empty() || !t1_list.empty())) {
            for (size_t k = 0; k < L; ++k) {
                uint32_t best_v = N;
                double best_sc = 1e18;
                const auto& pool_src = !t2_list.empty() ? t2_list : t1_list;
                for (int tries = 0; tries < 36; ++tries) {
                    uint32_t v = pool_src[rng() % pool_src.size()];
                    if (in_I[v]) continue;
                    double sc = freq[v] * 1.5 + (tabu_until[v] > step_cnt ? 25.0 : 0.0);
                    if (profile == 3) sc += dual_cost(v) * 0.4;
                    sc += static_cast<double>(rng() % 100) * 0.03;
                    if (sc < best_sc) { best_sc = sc; best_v = v; }
                }
                if (best_v < N) force_add_v(best_v, 10);
            }
            fill_free(true);
        } else {
            size_t pct = 10 + static_cast<size_t>(rng() % 16);
            size_t to_rem = std::max<size_t>(2, (K * pct) / 100);
            std::vector<std::pair<double, uint32_t>> sc;
            sc.reserve(K);
            for (uint32_t u : I_list) sc.emplace_back(freq[u] * 1.5 + (rng() % 100) * 0.1, u);
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (size_t i = 0; i < to_rem && i < sc.size(); ++i) rem_v(sc[i].second);
            fill_free(true);
        }
    }

    void konig_crossover(const std::vector<uint32_t>& IA, const std::vector<uint32_t>& IB) {
        std::vector<uint8_t> mark(N, 0);
        for (uint32_t u : IA) mark[u] |= 1;
        for (uint32_t u : IB) mark[u] |= 2;

        std::vector<uint32_t> C, A, B;
        for (uint32_t u : IA) {
            if (mark[u] == 3) C.push_back(u);
            else A.push_back(u);
        }
        for (uint32_t u : IB) if (mark[u] == 2) B.push_back(u);
        if ((rng() & 1ULL) != 0) std::swap(A, B);

        const int na = static_cast<int>(A.size());
        const int nb = static_cast<int>(B.size());
        std::vector<uint32_t> result = C;

        if (na > 0 && nb > 0) {
            sub_mis.init_buckets(M);
            sub_mis.touched_y.clear();
            sub_mis.node_next.clear();
            sub_mis.node_idx.clear();
            for (int i = 0; i < na; ++i) {
                for (const SubId* it = g.d3_begin(A[i]); it != g.d3_end(A[i]); ++it) {
                    SubId y = *it;
                    int32_t h = sub_mis.head[y];
                    if (h == -1) sub_mis.touched_y.push_back(y);
                    int32_t ne = static_cast<int32_t>(sub_mis.node_next.size());
                    sub_mis.node_next.push_back(h);
                    sub_mis.node_idx.push_back(static_cast<uint16_t>(i));
                    sub_mis.head[y] = ne;
                }
            }
            std::vector<std::vector<int>> bip(na);
            std::vector<int> seen_a(na, -1);
            for (int j = 0; j < nb; ++j) {
                for (const SubId* it = g.d3_begin(B[j]); it != g.d3_end(B[j]); ++it) {
                    for (int32_t e = sub_mis.head[*it]; e != -1; e = sub_mis.node_next[e]) {
                        int i = sub_mis.node_idx[e];
                        if (seen_a[i] != j) {
                            seen_a[i] = j;
                            bip[i].push_back(j);
                        }
                    }
                }
            }
            for (SubId y : sub_mis.touched_y) sub_mis.head[y] = -1;

            std::vector<int> match_b(nb, -1), match_a(na, -1);
            std::vector<uint8_t> vis(nb, 0);
            auto dfs = [&](auto& self, int u) -> bool {
                for (int v : bip[u]) {
                    if (vis[v]) continue;
                    vis[v] = 1;
                    if (match_b[v] == -1 || self(self, match_b[v])) {
                        match_b[v] = u; match_a[u] = v; return true;
                    }
                }
                return false;
            };
            for (int i = 0; i < na; ++i) {
                std::fill(vis.begin(), vis.end(), 0);
                dfs(dfs, i);
            }
            std::vector<uint8_t> zA(na, 0), zB(nb, 0);
            std::queue<int> q;
            for (int i = 0; i < na; ++i) if (match_a[i] == -1) { zA[i] = 1; q.push(i); }
            while (!q.empty()) {
                int u = q.front(); q.pop();
                for (int v : bip[u]) {
                    if (v == match_a[u] || zB[v]) continue;
                    zB[v] = 1;
                    int mu = match_b[v];
                    if (mu != -1 && !zA[mu]) { zA[mu] = 1; q.push(mu); }
                }
            }
            for (int i = 0; i < na; ++i) if (zA[i]) result.push_back(A[i]);
            for (int j = 0; j < nb; ++j) if (!zB[j]) result.push_back(B[j]);
        } else {
            result.insert(result.end(), A.begin(), A.end());
            result.insert(result.end(), B.begin(), B.end());
        }

        load_set(result);
        descent();
    }

    void weight_seam_crossover(const std::vector<uint32_t>& IA_in, const std::vector<uint32_t>& IB_in) {
        if (!g.has_wt) { konig_crossover(IA_in, IB_in); return; }
        // For s=3, need |wt(u) - wt(v)| >= 4 to guarantee LCS(u, v) <= n - 4.
        int c_min = g.folded_wt ? 1 : 2;
        int c_max = g.folded_wt ? (g.n / 2 - 4) : (g.n - 4);
        if (c_max < c_min) { konig_crossover(IA_in, IB_in); return; }

        const auto& IA = ((rng() & 1ULL) != 0) ? IA_in : IB_in;
        const auto& IB = (&IA == &IA_in) ? IB_in : IA_in;

        int c = c_min + static_cast<int>(rng() % (c_max - c_min + 1));
        std::vector<uint32_t> base;
        base.reserve(IA.size());
        for (uint32_t u : IA) if (g.wt[u] <= c) base.push_back(u);
        for (uint32_t v : IB) if (g.wt[v] >= c + 4) base.push_back(v);

        load_set(base);
        if (free_list.size() >= 2 && free_list.size() <= 200) {
            std::vector<uint32_t> F = free_list, S;
            if (sub_mis.solve(g, F, 0, 25000, S, &rng)) {
                for (uint32_t v : S) { add_v(v); freq[v]++; }
            }
        }
        descent();
    }
};

static std::vector<std::vector<uint32_t>> run_quotient_phase(
    const HyperGraph& qg, double budget_s, int threads,
    int plateau_steps, int lns_rounds, int min_m, int max_m, const char* tag,
    bool use_xover, uint64_t seed_offset,
    std::chrono::steady_clock::time_point t_start,
    size_t orbit_mult, std::atomic<size_t>* global_best) {

    std::vector<std::vector<uint32_t>> top_sols;
    if (qg.N == 0 || budget_s < 0.2) return top_sols;

    GlobalPool qpool(qg, "", t_start, orbit_mult, global_best);
    auto t_end = std::chrono::steady_clock::now() + std::chrono::duration<double>(budget_s);
    std::atomic<uint64_t> cycles{0};

    #pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        uint64_t seed = 0x243f6a8885a308d3ULL ^ (static_cast<uint64_t>(tid + 1) * 0x13198a2e03707344ULL) ^
                        (seed_offset * 0x9e3779b97f4a7c15ULL) ^
                        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        HyperWorker ws(qg, tid, seed);
        ws.bls_search(plateau_steps, lns_rounds, min_m, max_m, &qpool.best_size_atomic);
        qpool.submit(ws.I_list, tid, tag, false);

        uint32_t stag = 0;
        int iter = 0;
        while (std::chrono::steady_clock::now() < t_end) {
            iter++;
            cycles.fetch_add(1, std::memory_order_relaxed);
            size_t before = ws.I_list.size();

            if (use_xover && (iter % 12) == 0) {
                std::vector<uint32_t> A, B;
                if (qpool.sample_pair(ws.rng, A, B)) {
                    const auto& P1 = (ws.rng() & 1ULL) ? ws.I_list : A;
                    if (ws.rng() & 1ULL) ws.weight_seam_crossover(P1, B);
                    else ws.konig_crossover(P1, B);
                } else {
                    ws.bls_perturb(stag);
                }
            } else {
                if ((tid % 2 == 0) && (iter % 35) == 0 && (ws.rng() % 3 == 0)) {
                    std::vector<uint32_t> el;
                    if (qpool.sample_elite(ws.rng, el)) ws.load_set(el);
                }
                ws.bls_perturb(stag);
            }
            ws.bls_search(plateau_steps, lns_rounds, min_m, max_m, &qpool.best_size_atomic);
            qpool.submit(ws.I_list, tid, tag, false);
            if (ws.I_list.size() > before) stag = 0;
            else stag++;
        }
    }

    std::cout << "[" << tag << "] best_orbits=" << qpool.best_size
              << " cycles=" << cycles.load() << " elites=" << qpool.elites.size() << "\n" << std::flush;
    for (const auto& sol : qpool.elites) top_sols.push_back(sol.codewords);
    return top_sols;
}

static void load_seeds_from_dir(const HyperGraph& g, GlobalPool& pool, const std::string& seed_dir) {
    if (seed_dir.empty() || !fs::exists(seed_dir) || !fs::is_directory(seed_dir)) return;

    std::string prefix = "best_s3_n" + std::to_string(g.n) + "_size";
    std::string latest_name = "latest_s3_n" + std::to_string(g.n) + ".txt";
    std::vector<fs::path> files;

    for (const auto& entry : fs::directory_iterator(seed_dir)) {
        if (!entry.is_regular_file()) continue;
        std::string fn = entry.path().filename().string();
        if (fn == latest_name || (fn.rfind(prefix, 0) == 0 && fn.size() > 4 && fn.substr(fn.size() - 4) == ".txt")) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());

    size_t loaded = 0, max_sz = 0;
    for (const auto& p : files) {
        std::ifstream ifs(p);
        std::string line;
        std::vector<uint32_t> words;
        bool ok = true;
        while (std::getline(ifs, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            if (static_cast<int>(line.size()) != g.n) { ok = false; break; }
            uint32_t val = 0;
            for (char ch : line) {
                if (ch != '0' && ch != '1') { ok = false; break; }
                val = (val << 1) | (ch - '0');
            }
            if (!ok) break;
            words.push_back(val);
        }
        if (ok && !words.empty() && pool.verify_hyper_is(words)) {
            if (words.size() > max_sz) max_sz = words.size();
            pool.submit(std::move(words), -1, "SEED", true);
            loaded++;
        }
    }
    if (loaded > 0) {
        std::cout << "[Seeds] Loaded " << loaded << " verified seed file(s) from " << seed_dir
                  << " (max size=" << max_sz << ")\n" << std::flush;
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <n> <seconds> [threads=24] [out_dir=results_s3] [seed_dir=\"\"] [mode=full] [seed_offset=0]\n";
        return 2;
    }
    int n = std::atoi(argv[1]);
    double total_seconds = std::atof(argv[2]);
    int threads = (argc >= 4) ? std::atoi(argv[3]) : 24;
    std::string out_dir = (argc >= 5) ? argv[4] : "results_s3";
    std::string seed_dir = (argc >= 6) ? argv[5] : "";
    std::string mode = (argc >= 7) ? argv[6] : "full";
    uint64_t seed_offset = (argc >= 8) ? std::strtoull(argv[7], nullptr, 10) : 0ULL;
    if (threads < 1) threads = 1;

    if (mode != "full" && mode != "no_sym" && mode != "no_lns" && mode != "no_xover") {
        std::cerr << "Unknown mode: " << mode << " (expected full|no_sym|no_lns|no_xover)\n";
        return 2;
    }
    const bool use_sym = (mode != "no_sym");
    const bool use_lns = (mode != "no_lns");
    const bool use_xover = (mode != "no_xover");

    std::cout << "=== Hypergraph 3-Deletion Solver | n=" << n << " s=3 time=" << total_seconds
              << "s threads=" << threads << " out=" << out_dir
              << " seeds=" << (seed_dir.empty() ? "<none>" : seed_dir)
              << " mode=" << mode << " seed_offset=" << seed_offset << " ===\n" << std::flush;

    auto t_start = std::chrono::steady_clock::now();
    std::atomic<size_t> global_best_full{0};

    double b_v4 = 0.0, b_comp = 0.0;
    if (use_sym) {
        if (!seed_dir.empty()) {
            b_v4 = std::clamp(total_seconds * 0.08, 1.5, 10.0);
            b_comp = std::clamp(total_seconds * 0.37, 2.5, 65.0);
        } else {
            b_v4 = std::clamp(total_seconds * 0.12, 1.5, 15.0);
            b_comp = std::clamp(total_seconds * 0.38, 2.5, 65.0);
        }
        if (total_seconds < 10.0) {
            b_v4 = total_seconds * 0.15;
            b_comp = total_seconds * 0.35;
        }
    }

    // Phase 1A: SYM_V4 Quotient
    std::vector<std::vector<uint32_t>> phase1_candidates;
    std::vector<std::vector<uint32_t>> comp_candidates;
    if (use_sym) {
        {
            std::vector<std::vector<uint32_t>> orb_members;
            HyperGraph qv4 = build_v4_quotient(n, threads, orb_members);
            int v4_lns = use_lns ? 6 : 0;
            int v4_max_m = (n >= 19) ? 6 : 9;
            auto sols = run_quotient_phase(qv4, b_v4, threads, 25, v4_lns, 3, v4_max_m, "SYM_V4",
                                           use_xover, seed_offset, t_start, 4, &global_best_full);
            for (const auto& s : sols) {
                std::vector<uint32_t> full;
                full.reserve(s.size() * 4);
                for (uint32_t oid : s) {
                    for (uint32_t u : orb_members[oid]) full.push_back(u);
                }
                phase1_candidates.push_back(std::move(full));
            }
        }

        // Phase 1B: SYM_COMP Quotient
        {
            std::vector<uint32_t> orig_x;
            HyperGraph hcomp = build_comp_quotient(n, threads, orig_x);
            const uint32_t xmask = (1u << n) - 1u;
            int comp_lns = use_lns ? 6 : 0;
            int comp_max_m = (n >= 19) ? 6 : ((n >= 17) ? 7 : 9);
            auto sols = run_quotient_phase(hcomp, b_comp, threads, 35, comp_lns, 3, comp_max_m, "SYM_COMP",
                                           use_xover, seed_offset, t_start, 2, &global_best_full);
            for (const auto& s : sols) {
                std::vector<uint32_t> full;
                full.reserve(s.size() * 2);
                for (uint32_t oid : s) {
                    uint32_t x = orig_x[oid];
                    full.push_back(x);
                    full.push_back(x ^ xmask);
                }
                comp_candidates.push_back(std::move(full));
            }
        }
    }

    // Phase 2: Full Asymmetric HyperGraph
    HyperGraph g = build_full_hypergraph(n, threads);
    GlobalPool pool(g, out_dir, t_start, 1, &global_best_full);

    load_seeds_from_dir(g, pool, seed_dir);
    for (auto& s : phase1_candidates) pool.submit(std::move(s), 0, "SYM_V4", true);
    for (auto& s : comp_candidates) pool.submit(std::move(s), 0, "SYM_COMP", true);
    std::vector<std::vector<uint32_t>>().swap(phase1_candidates);
    std::vector<std::vector<uint32_t>>().swap(comp_candidates);

    auto t_end = t_start + std::chrono::duration<double>(total_seconds);
    std::cout << "[Phase 2] Launching " << threads << "-thread Full Hypergraph s=3 BLS + Gated Deep-LNS...\n" << std::flush;

    std::atomic<uint64_t> total_cycles{0};
    std::atomic<uint64_t> total_lns{0};
    std::atomic<uint64_t> total_lns_F{0};

    const int plateau_steps = (n <= 12) ? 25 : 35;
    const int lns_rounds = use_lns ? 6 : 0;
    const int min_m = 3;
    const int max_m = (n >= 19) ? 5 : ((n >= 17) ? 6 : 8);

    #pragma omp parallel num_threads(threads)
    {
        int tid = omp_get_thread_num();
        uint64_t seed = 0x517cc1b727220a95ULL ^ (static_cast<uint64_t>(tid + 1) * 0x9e3779b97f4a7c15ULL) ^
                        (seed_offset * 0xbf58476d1ce4e5b9ULL) ^
                        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        HyperWorker ws(g, tid, seed);

        std::vector<uint32_t> init_sol;
        if ((tid % 2 == 0) && pool.sample_elite(ws.rng, init_sol)) {
            ws.load_set(init_sol);
        }
        ws.bls_search(plateau_steps, lns_rounds, min_m, max_m, &pool.best_size_atomic);
        pool.submit(ws.I_list, tid, "P2_INIT");

        uint32_t stag = 0;
        int iter = 0;
        while (std::chrono::steady_clock::now() < t_end) {
            iter++;
            total_cycles.fetch_add(1, std::memory_order_relaxed);
            size_t prev_sz = ws.I_list.size();

            if (use_xover && (iter % 15) == 0) {
                std::vector<uint32_t> A, B;
                if (pool.sample_pair(ws.rng, A, B)) {
                    const auto& P1 = (ws.rng() & 1ULL) ? ws.I_list : A;
                    if (ws.rng() & 1ULL) ws.weight_seam_crossover(P1, B);
                    else ws.konig_crossover(P1, B);
                } else {
                    ws.bls_perturb(stag);
                }
            } else {
                if ((tid % 2 == 0) && (iter % 40) == 0 && (ws.rng() % 3 == 0)) {
                    std::vector<uint32_t> el;
                    if (pool.sample_elite(ws.rng, el)) ws.load_set(el);
                }
                ws.bls_perturb(stag);
            }

            ws.bls_search(plateau_steps, lns_rounds, min_m, max_m, &pool.best_size_atomic);
            if (ws.I_list.size() > prev_sz) stag = 0;
            else stag++;

            const char* tag = (ws.profile <= 1) ? "BLS_UNBIASED" : ((ws.profile == 2) ? "BLS_D3" : "BLS_DUAL");
            pool.submit(ws.I_list, tid, tag);
        }
        total_lns.fetch_add(ws.lns_calls, std::memory_order_relaxed);
        total_lns_F.fetch_add(ws.lns_F_sum, std::memory_order_relaxed);
    }

    auto t_finish = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t_finish - t_start).count();
    uint64_t lc = total_lns.load();
    double avg_F = lc > 0 ? static_cast<double>(total_lns_F.load()) / lc : 0.0;

    std::cout << "=== DONE | n=" << n << " s=3 | best_size=" << pool.best_size
              << " | best_total_d3=" << pool.best_vol
              << " | bls_cycles=" << total_cycles.load()
              << " | lns_calls=" << lc
              << " | avg_LNS_F=" << std::fixed << std::setprecision(1) << avg_F
              << " | elites=" << pool.elites.size()
              << " | elapsed=" << std::setprecision(2) << elapsed << "s ===\n" << std::flush;

    return 0;
}
