#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <omp.h>

// Completely solver-independent exact integer dual LP certificate verifier.
// Zero floating-point arithmetic is used anywhere in this verification binary.

namespace {

struct ParsedCert {
    int q = 0;
    int n = 0;
    int s = 0;
    bool bio = false;
    int max_run = 2;
    uint64_t N_active = 0;
    uint64_t M_subseq = 0;
    uint64_t B = 0;
    uint64_t sum_a = 0;
    uint64_t certified_ub = 0;
    std::vector<uint64_t> a;
};

static inline void skip_ws(const std::string& buf, size_t& pos) {
    while (pos < buf.size() && std::isspace(static_cast<unsigned char>(buf[pos]))) ++pos;
}

static std::string parse_string(const std::string& buf, size_t& pos) {
    skip_ws(buf, pos);
    if (pos >= buf.size() || buf[pos] != '"') {
        std::cerr << "JSON error: expected '\"' at pos " << pos << "\n";
        std::exit(1);
    }
    ++pos;
    std::string out;
    while (pos < buf.size() && buf[pos] != '"') {
        if (buf[pos] == '\\' && pos + 1 < buf.size()) ++pos;
        out.push_back(buf[pos++]);
    }
    if (pos >= buf.size() || buf[pos] != '"') {
        std::cerr << "JSON error: unterminated string\n";
        std::exit(1);
    }
    ++pos;
    return out;
}

static uint64_t parse_uint(const std::string& buf, size_t& pos) {
    skip_ws(buf, pos);
    if (pos >= buf.size() || !std::isdigit(static_cast<unsigned char>(buf[pos]))) {
        std::cerr << "JSON error: expected non-negative integer at pos " << pos << "\n";
        std::exit(1);
    }
    __uint128_t val = 0;
    while (pos < buf.size() && std::isdigit(static_cast<unsigned char>(buf[pos]))) {
        val = val * 10 + static_cast<uint64_t>(buf[pos] - '0');
        if (val > std::numeric_limits<uint64_t>::max()) {
            std::cerr << "JSON error: integer overflow\n";
            std::exit(1);
        }
        ++pos;
    }
    if (pos < buf.size() && (buf[pos] == '.' || buf[pos] == 'e' || buf[pos] == 'E')) {
        std::cerr << "JSON error: non-integer numeric literal disallowed in exact verifier\n";
        std::exit(1);
    }
    return static_cast<uint64_t>(val);
}

static void skip_json_value(const std::string& buf, size_t& pos) {
    skip_ws(buf, pos);
    if (pos >= buf.size()) return;
    if (buf[pos] == '"') {
        parse_string(buf, pos);
    } else if (buf.compare(pos, 4, "null") == 0) {
        pos += 4;
    } else if (buf.compare(pos, 4, "true") == 0) {
        pos += 4;
    } else if (buf.compare(pos, 5, "false") == 0) {
        pos += 5;
    } else if (std::isdigit(static_cast<unsigned char>(buf[pos]))) {
        while (pos < buf.size() && (std::isdigit(static_cast<unsigned char>(buf[pos])) || buf[pos] == '.')) ++pos;
    } else {
        std::cerr << "JSON error: unsupported token at pos " << pos << "\n";
        std::exit(1);
    }
}

static ParsedCert load_cert_json(const std::string& path) {
    std::string content;
    if (path == "-") {
        std::ostringstream ss;
        ss << std::cin.rdbuf();
        content = ss.str();
    } else {
        std::ifstream ifs(path);
        if (!ifs) {
            std::cerr << "Failed to open certificate file: " << path << "\n";
            std::exit(1);
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        content = ss.str();
    }

    ParsedCert cert;
    size_t pos = 0;
    skip_ws(content, pos);
    if (pos >= content.size() || content[pos] != '{') {
        std::cerr << "JSON error: expected '{'\n";
        std::exit(1);
    }
    ++pos;
    bool has_max_run = false;
    while (pos < content.size()) {
        skip_ws(content, pos);
        if (content[pos] == '}') {
            ++pos;
            break;
        }
        if (content[pos] == ',') {
            ++pos;
            continue;
        }
        std::string key = parse_string(content, pos);
        skip_ws(content, pos);
        if (pos >= content.size() || content[pos] != ':') {
            std::cerr << "JSON error: expected ':' after key " << key << "\n";
            std::exit(1);
        }
        ++pos;
        skip_ws(content, pos);
        if (key == "q") cert.q = static_cast<int>(parse_uint(content, pos));
        else if (key == "n") cert.n = static_cast<int>(parse_uint(content, pos));
        else if (key == "s") cert.s = static_cast<int>(parse_uint(content, pos));
        else if (key == "bio") {
            if (content.compare(pos, 4, "true") == 0) { cert.bio = true; pos += 4; }
            else if (content.compare(pos, 5, "false") == 0) { cert.bio = false; pos += 5; }
            else { std::cerr << "JSON error: invalid bool for bio\n"; std::exit(1); }
        } else if (key == "max_run") {
            if (content.compare(pos, 4, "null") == 0) {
                pos += 4;
            } else {
                cert.max_run = static_cast<int>(parse_uint(content, pos));
                has_max_run = true;
            }
        } else if (key == "N_active") cert.N_active = parse_uint(content, pos);
        else if (key == "M_subseq") cert.M_subseq = parse_uint(content, pos);
        else if (key == "B") cert.B = parse_uint(content, pos);
        else if (key == "sum_a") cert.sum_a = parse_uint(content, pos);
        else if (key == "certified_ub") cert.certified_ub = parse_uint(content, pos);
        else if (key == "a") {
            if (content[pos] != '[') {
                std::cerr << "JSON error: expected '[' for 'a'\n";
                std::exit(1);
            }
            ++pos;
            while (pos < content.size()) {
                skip_ws(content, pos);
                if (content[pos] == ']') {
                    ++pos;
                    break;
                }
                if (content[pos] == ',') {
                    ++pos;
                    continue;
                }
                cert.a.push_back(parse_uint(content, pos));
            }
        } else {
            skip_json_value(content, pos);
        }
    }
    if (!has_max_run) cert.max_run = 2;
    return cert;
}

static bool check_bio_digits(const int* digits, int n, int max_run) {
    int gc = 0;
    int run = 0;
    int prev = -1;
    for (int i = 0; i < n; ++i) {
        int d = digits[i];
        if (d == 1 || d == 2) gc++;
        if (d == prev) {
            if (++run > max_run) return false;
        } else {
            prev = d;
            run = 1;
        }
    }
    return gc >= (n / 2) && gc <= ((n + 1) / 2);
}

static uint64_t pow_uint64(uint64_t base, int exp) {
    uint64_t r = 1;
    for (int i = 0; i < exp; ++i) r *= base;
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <cert.json | -> [threads]\n";
        return 2;
    }
    std::string path = argv[1];
    int threads = (argc >= 3) ? std::max(1, std::atoi(argv[2])) : omp_get_max_threads();

    ParsedCert cert = load_cert_json(path);
    if (cert.n <= cert.s || cert.n > 31 || (cert.q != 2 && cert.q != 4) || (cert.s != 2 && cert.s != 3)) {
        std::cerr << "Unsupported parameters: q=" << cert.q << " n=" << cert.n << " s=" << cert.s << "\n";
        return 1;
    }

    uint64_t expected_M = pow_uint64(static_cast<uint64_t>(cert.q), cert.n - cert.s);
    uint64_t total_words = pow_uint64(static_cast<uint64_t>(cert.q), cert.n);
    if (cert.M_subseq != expected_M || cert.a.size() != expected_M) {
        std::cerr << "Certificate M_subseq mismatch\n";
        return 1;
    }

    __uint128_t actual_sum = 0;
    for (uint64_t v : cert.a) actual_sum += v;
    if (actual_sum != cert.sum_a || cert.B == 0 || (cert.sum_a / cert.B) != cert.certified_ub) {
        std::cerr << "Certificate summary inequality check failed!\n";
        return 1;
    }

    uint64_t active_cnt = 0;
    uint64_t min_ball = std::numeric_limits<uint64_t>::max();

    #pragma omp parallel num_threads(threads) reduction(+ : active_cnt) reduction(min : min_ball)
    {
        int digits[32];
        std::vector<uint64_t> subseqs;
        subseqs.reserve(1200);

        #pragma omp for schedule(dynamic, 1024)
        for (uint64_t x = 0; x < total_words; ++x) {
            uint64_t tmp = x;
            for (int pos = cert.n - 1; pos >= 0; --pos) {
                digits[pos] = static_cast<int>(tmp % static_cast<uint64_t>(cert.q));
                tmp /= static_cast<uint64_t>(cert.q);
            }
            if (cert.bio && !check_bio_digits(digits, cert.n, cert.max_run)) continue;

            active_cnt += 1;
            subseqs.clear();
            if (cert.s == 2) {
                for (int i = 0; i < cert.n; ++i) {
                    for (int j = i + 1; j < cert.n; ++j) {
                        uint64_t y = 0;
                        for (int k = 0; k < cert.n; ++k) {
                            if (k != i && k != j) y = y * static_cast<uint64_t>(cert.q) + static_cast<uint64_t>(digits[k]);
                        }
                        subseqs.push_back(y);
                    }
                }
            } else {
                for (int i = 0; i < cert.n; ++i) {
                    for (int j = i + 1; j < cert.n; ++j) {
                        for (int l = j + 1; l < cert.n; ++l) {
                            uint64_t y = 0;
                            for (int k = 0; k < cert.n; ++k) {
                                if (k != i && k != j && k != l) {
                                    y = y * static_cast<uint64_t>(cert.q) + static_cast<uint64_t>(digits[k]);
                                }
                            }
                            subseqs.push_back(y);
                        }
                    }
                }
            }
            std::sort(subseqs.begin(), subseqs.end());
            auto last = std::unique(subseqs.begin(), subseqs.end());

            __uint128_t ball_sum = 0;
            for (auto it = subseqs.begin(); it != last; ++it) {
                ball_sum += cert.a[*it];
            }
            uint64_t bs64 = (ball_sum > std::numeric_limits<uint64_t>::max())
                                ? std::numeric_limits<uint64_t>::max()
                                : static_cast<uint64_t>(ball_sum);
            if (bs64 < min_ball) min_ball = bs64;
        }
    }

    if (active_cnt != cert.N_active || min_ball != cert.B || (cert.sum_a / min_ball) != cert.certified_ub) {
        std::cerr << "VERIFICATION FAILED: active_cnt=" << active_cnt << " (expected " << cert.N_active
                  << "), min_ball=" << min_ball << " (expected " << cert.B << ")\n";
        return 1;
    }

    std::cout << "CERT VERIFIED OK (CPP EXACT INT): " << path
              << " q=" << cert.q << " n=" << cert.n << " s=" << cert.s
              << " bio=" << (cert.bio ? "true" : "false")
              << " N=" << active_cnt << " M=" << expected_M
              << " sum_a=" << cert.sum_a << " B=" << min_ball
              << " UB=" << cert.certified_ub << "\n";
    return 0;
}
