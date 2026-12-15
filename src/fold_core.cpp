// FOLD C++20 Core Engine: High-Performance Hardware-Native Kernels
// Accelerated with 128-bit modular arithmetic and OpenMP multi-threading.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <vector>
#include <queue>
#include <cmath>
#include <complex>
#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

inline uint64_t mulmod_61(uint64_t a, uint64_t b, uint64_t p) {
#if defined(__SIZEOF_INT128__)
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a % p) * (b % p)) % p);
#else
    uint64_t res = 0;
    a %= p; b %= p;
    while (b > 0) {
        if (b & 1) { res = (res + a) % p; }
        a = (a + a) % p;
        b >>= 1;
    }
    return res;
#endif
}

inline int64_t invmod_61(int64_t a, int64_t p) {
    int64_t t = 0, newt = 1, r = p, newr = a % p;
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = newt; newt = t - q * newt; t = tmp_t;
        int64_t tmp_r = newr; newr = r - q * newr; r = tmp_r;
    }
    if (t < 0) t += p;
    return t;
}

std::vector<int64_t> csr_matvec_modp_cpp(
    int64_t n_rows,
    const std::vector<int64_t>& row_ptr,
    const std::vector<int64_t>& col_idx,
    const std::vector<int64_t>& vals,
    const std::vector<int64_t>& v,
    int64_t p
) {
    std::vector<int64_t> out(n_rows, 0);
    #pragma omp parallel for schedule(static) if (n_rows > 500)
    for (int64_t r = 0; r < n_rows; ++r) {
        int64_t start = row_ptr[r];
        int64_t end = row_ptr[r + 1];
        uint64_t acc = 0;
        for (int64_t k = start; k < end; ++k) {
            acc = (acc + mulmod_61(vals[k], v[col_idx[k]], p)) % p;
        }
        out[r] = static_cast<int64_t>(acc);
    }
    return out;
}

std::vector<int64_t> berlekamp_massey_modp_cpp(const std::vector<int64_t>& seq, int64_t p) {
    size_t n_seq = seq.size();
    std::vector<int64_t> c(n_seq + 2, 0), b(n_seq + 2, 0), t(n_seq + 2, 0);
    c[0] = 1; b[0] = 1;
    size_t len_c = 1, len_b = 1;
    size_t l_len = 0, m = 1;
    int64_t b_discr = 1;

    for (size_t n = 0; n < n_seq; ++n) {
        int64_t discr = seq[n] % p;
        for (size_t i = 1; i <= l_len; ++i) {
            discr = (discr + mulmod_61(c[i], seq[n - i], p)) % p;
        }
        if (discr == 0) {
            ++m;
        } else {
            for (size_t i = 0; i < len_c; ++i) t[i] = c[i];
            size_t len_t = len_c;
            int64_t coef = mulmod_61(discr, invmod_61(b_discr, p), p);
            if (len_c < len_b + m) {
                len_c = len_b + m;
            }
            for (size_t i = 0; i < len_b; ++i) {
                int64_t sub_v = mulmod_61(coef, b[i], p);
                int64_t nv = c[i + m] - sub_v;
                if (nv < 0) nv += p;
                c[i + m] = nv;
            }
            if (2 * l_len <= n) {
                l_len = n + 1 - l_len;
                for (size_t i = 0; i < len_t; ++i) b[i] = t[i];
                len_b = len_t;
                b_discr = discr;
                m = 1;
            } else {
                ++m;
            }
        }
    }
    return std::vector<int64_t>(c.begin(), c.begin() + (l_len + 1));
}


struct FlatHashTable {
    size_t cap;
    uint64_t mask;
    std::vector<uint64_t> keys;
    std::vector<int64_t> vals;
    std::vector<uint8_t> used;
    size_t count;

    FlatHashTable(size_t initial_cap = 65536) : cap(initial_cap), mask(initial_cap - 1), count(0) {
        keys.resize(cap, 0);
        vals.resize(cap, 0);
        used.resize(cap, 0);
    }

    void rehash() {
        size_t new_cap = cap * 2;
        uint64_t new_mask = new_cap - 1;
        std::vector<uint64_t> nk(new_cap, 0);
        std::vector<int64_t> nv(new_cap, 0);
        std::vector<uint8_t> nu(new_cap, 0);
        size_t new_cnt = 0;
        for (size_t i = 0; i < cap; ++i) {
            if (used[i] && vals[i] != 0) {
                uint64_t k = keys[i];
                uint64_t h = k ^ (k >> 33);
                h *= 0xFF51AFD7ED558CCDULL;
                h ^= (h >> 33);
                size_t slot = static_cast<size_t>(h & new_mask);
                while (nu[slot]) {
                    slot = (slot + 1) & new_mask;
                }
                nu[slot] = 1;
                nk[slot] = k;
                nv[slot] = vals[i];
                new_cnt++;
            }
        }
        cap = new_cap;
        mask = new_mask;
        keys = std::move(nk);
        vals = std::move(nv);
        used = std::move(nu);
        count = new_cnt;
    }

    bool lookup_or_insert(uint64_t key, int64_t add_val, int64_t p) {
        if (count * 10 >= cap * 6) {
            rehash();
        }
        uint64_t h = key ^ (key >> 33);
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= (h >> 33);
        size_t slot = static_cast<size_t>(h & mask);
        while (used[slot]) {
            if (keys[slot] == key) {
                int64_t nv = vals[slot] + add_val;
                if (nv >= p) nv -= p;
                vals[slot] = nv;
                return false;
            }
            slot = (slot + 1) & mask;
        }
        used[slot] = 1;
        keys[slot] = key;
        vals[slot] = add_val;
        count++;
        return true;
    }

    int64_t pop_val(uint64_t key) {
        uint64_t h = key ^ (key >> 33);
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= (h >> 33);
        size_t slot = static_cast<size_t>(h & mask);
        while (used[slot]) {
            if (keys[slot] == key) {
                int64_t v = vals[slot];
                vals[slot] = 0;
                return v;
            }
            slot = (slot + 1) & mask;
        }
        return 0;
    }
};

std::pair<std::vector<uint64_t>, std::vector<int64_t>> pass1_heap_peel_modp_cpp(
    uint64_t init_key,
    int64_t M,
    int64_t bits_per_entry,
    int64_t n_circ,
    const std::vector<uint64_t>& sub_masks,
    const std::vector<uint64_t>& bc_masks,
    const std::vector<uint8_t>& is_affine,
    const std::vector<int64_t>& circ_lens,
    const std::vector<int64_t>& flat_indices,
    const std::vector<int64_t>& flat_coeffs,
    int64_t max_clen,
    int64_t p
) {
    uint64_t entry_mask = (1ULL << bits_per_entry) - 1ULL;
    uint64_t sum_shift = static_cast<uint64_t>(bits_per_entry * M);
    uint64_t sum_step = 1ULL << sum_shift;

    std::vector<uint64_t> shifts(M), unit_steps(M);
    for (int64_t i = 0; i < M; ++i) {
        uint64_t sh = static_cast<uint64_t>(bits_per_entry * (M - 1 - i));
        shifts[i] = sh;
        unit_steps[i] = 1ULL << sh;
    }

    FlatHashTable ht(65536);
    std::priority_queue<uint64_t> heap;

    ht.lookup_or_insert(init_key, 1, p);
    heap.push(init_key);

    std::vector<uint64_t> leaf_keys;
    std::vector<int64_t> leaf_vals;

    while (!heap.empty()) {
        uint64_t key = heap.top();
        heap.pop();
        int64_t coeff = ht.pop_val(key);
        if (coeff == 0) continue;

        uint64_t supp_mask = 0;
        for (int64_t i = 0; i < M; ++i) {
            if (((key >> shifts[i]) & entry_mask) != 0) {
                supp_mask |= 1ULL << i;
            }
        }

        int64_t matched_c = -1;
        for (int64_t c = 0; c < n_circ; ++c) {
            if (is_affine[c]) {
                if ((supp_mask & sub_masks[c]) == sub_masks[c]) {
                    matched_c = c;
                    break;
                }
            } else {
                if ((supp_mask & bc_masks[c]) == bc_masks[c]) {
                    matched_c = c;
                    break;
                }
            }
        }

        if (matched_c < 0) {
            leaf_keys.push_back(key);
            leaf_vals.push_back(coeff);
            continue;
        }

        int64_t c = matched_c;
        int64_t clen = circ_lens[c];
        size_t c_offset = static_cast<size_t>(c * max_clen);

        if (is_affine[c]) {
            for (int64_t k = 0; k < clen; ++k) {
                int64_t idx_i = flat_indices[c_offset + k];
                uint64_t new_key = key - sum_step - unit_steps[idx_i];
                int64_t step_v = mulmod_61(coeff, flat_coeffs[c_offset + k], p);
                if (step_v == 0) continue;
                if (ht.lookup_or_insert(new_key, step_v, p)) {
                    heap.push(new_key);
                }
            }
        } else {
            int64_t i_max = flat_indices[c_offset + clen - 1];
            uint64_t step_max = unit_steps[i_max];
            for (int64_t k = 0; k < clen - 1; ++k) {
                int64_t idx_i = flat_indices[c_offset + k];
                uint64_t new_key = key - unit_steps[idx_i] + step_max;
                int64_t step_v = mulmod_61(coeff, flat_coeffs[c_offset + k], p);
                if (step_v == 0) continue;
                if (ht.lookup_or_insert(new_key, step_v, p)) {
                    heap.push(new_key);
                }
            }
        }
    }
    return {leaf_keys, leaf_vals};
}

std::vector<std::pair<std::vector<uint64_t>, std::vector<int64_t>>> pass1_heap_peel_multi_prime_cpp(
    uint64_t init_key,
    int64_t M,
    int64_t bits_per_entry,
    int64_t n_circ,
    const std::vector<uint64_t>& sub_masks,
    const std::vector<uint64_t>& bc_masks,
    const std::vector<uint8_t>& is_affine,
    const std::vector<int64_t>& circ_lens,
    const std::vector<int64_t>& flat_indices,
    const std::vector<std::vector<int64_t>>& prime_flat_coeffs,
    int64_t max_clen,
    const std::vector<int64_t>& primes
) {
    size_t num_p = primes.size();
    std::vector<std::pair<std::vector<uint64_t>, std::vector<int64_t>>> results(num_p);
    #pragma omp parallel for schedule(dynamic)
    for (size_t pi = 0; pi < num_p; ++pi) {
        results[pi] = pass1_heap_peel_modp_cpp(
            init_key, M, bits_per_entry, n_circ,
            sub_masks, bc_masks, is_affine, circ_lens,
            flat_indices, prime_flat_coeffs[pi], max_clen, primes[pi]
        );
    }
    return results;
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> peel_1d_linear_modp_cpp(
    const std::vector<int64_t>& num_mod,
    const std::vector<int64_t>& lin_cs,
    const std::vector<int64_t>& lin_ms,
    int64_t bits_per_entry,
    int64_t p
) {
    size_t K = lin_cs.size();
    int64_t sum_init = 0;
    int64_t max_m = 0;
    for (size_t j = 0; j < K; ++j) {
        sum_init += lin_ms[j];
        if (lin_ms[j] > max_m) max_m = lin_ms[j];
    }

    uint64_t entry_mask = (1ULL << bits_per_entry) - 1ULL;
    uint64_t sum_shift = static_cast<uint64_t>(bits_per_entry * K);
    uint64_t sum_step = 1ULL << sum_shift;

    std::vector<uint64_t> shifts(K), unit_steps(K);
    uint64_t init_key = static_cast<uint64_t>(sum_init) << sum_shift;
    for (size_t j = 0; j < K; ++j) {
        uint64_t sh = static_cast<uint64_t>(bits_per_entry * (K - 1 - j));
        shifts[j] = sh;
        unit_steps[j] = 1ULL << sh;
        init_key |= static_cast<uint64_t>(lin_ms[j]) << sh;
    }

    FlatHashTable ht(4096);
    std::priority_queue<uint64_t> heap;
    ht.lookup_or_insert(init_key, 1, p);
    heap.push(init_key);

    int64_t poly_scale = 0;
    std::vector<int64_t> leaf_coeffs(K * (max_m + 1), 0);

    while (!heap.empty()) {
        uint64_t key = heap.top();
        heap.pop();
        int64_t coeff = ht.pop_val(key);
        if (coeff == 0) continue;

        int64_t nz_cnt = 0;
        int64_t j1 = -1, j2 = -1, pw1 = 0;
        for (size_t j = 0; j < K; ++j) {
            int64_t pw = static_cast<int64_t>((key >> shifts[j]) & entry_mask);
            if (pw > 0) {
                if (nz_cnt == 0) { j1 = static_cast<int64_t>(j); pw1 = pw; }
                else if (nz_cnt == 1) { j2 = static_cast<int64_t>(j); }
                nz_cnt++;
                if (nz_cnt >= 2) break;
            }
        }

        if (nz_cnt == 0) {
            poly_scale = (poly_scale + coeff) % p;
            continue;
        }
        if (nz_cnt == 1) {
            leaf_coeffs[j1 * (max_m + 1) + pw1] = (leaf_coeffs[j1 * (max_m + 1) + pw1] + coeff) % p;
            continue;
        }

        int64_t diff = (lin_cs[j2] - lin_cs[j1]) % p;
        if (diff < 0) diff += p;
        int64_t inv_diff = invmod_61(diff, p);
        int64_t c_pos = mulmod_61(coeff, inv_diff, p);
        int64_t c_neg = (p - c_pos) % p;

        uint64_t k1 = key - sum_step - unit_steps[j2];
        uint64_t k2 = key - sum_step - unit_steps[j1];
        if (ht.lookup_or_insert(k1, c_pos, p)) heap.push(k1);
        if (ht.lookup_or_insert(k2, c_neg, p)) heap.push(k2);
    }

    size_t n_num = num_mod.size();
    std::vector<int64_t> poly_acc(n_num, 0);
    if (poly_scale != 0) {
        for (size_t i = 0; i < n_num; ++i) {
            poly_acc[i] = mulmod_61(num_mod[i], poly_scale, p);
        }
    }

    std::vector<int64_t> lin_gammas(K * (max_m + 1), 0);
    std::vector<int64_t> cur(n_num, 0);

    for (size_t j = 0; j < K; ++j) {
        int64_t cj = lin_cs[j];
        for (int64_t k_pow = 1; k_pow <= max_m; ++k_pow) {
            int64_t lc = leaf_coeffs[j * (max_m + 1) + k_pow];
            if (lc == 0) continue;
            for (size_t i = 0; i < n_num; ++i) cur[i] = mulmod_61(num_mod[i], lc, p);
            size_t cur_len = n_num;
            for (int64_t s_pw = k_pow; s_pw >= 1; --s_pw) {
                int64_t rem = 0;
                if (cur_len == 1) {
                    rem = cur[0];
                    cur_len = 0;
                } else {
                    rem = cur[cur_len - 1];
                    for (int64_t i = static_cast<int64_t>(cur_len) - 2; i >= 0; --i) {
                        int64_t nxt = cur[i] - mulmod_61(rem, cj, p);
                        if (nxt < 0) nxt += p;
                        cur[i] = rem;
                        rem = nxt;
                    }
                    cur_len--;
                }
                if (rem != 0) {
                    lin_gammas[j * (max_m + 1) + s_pw] = (lin_gammas[j * (max_m + 1) + s_pw] + rem) % p;
                }
                if (cur_len == 0) break;
            }
            for (size_t i = 0; i < cur_len; ++i) {
                poly_acc[i] = (poly_acc[i] + cur[i]) % p;
            }
        }
    }
    return {poly_acc, lin_gammas};
}


PYBIND11_MODULE(_core, m) {
    m.doc() = "FOLD C++20 Hardware-Native Core Acceleration Engine";
    m.def("mulmod_61", &mulmod_61, "Single-instruction 128-bit modular multiplication");
    m.def("invmod_61", &invmod_61, "Modular inverse via extended GCD");
    m.def("csr_matvec_modp", &csr_matvec_modp_cpp, "OpenMP CSR sparse matvec mod p");
    m.def("berlekamp_massey_modp", &berlekamp_massey_modp_cpp, "Berlekamp-Massey mod p");
    m.def("pass1_heap_peel_modp", &pass1_heap_peel_modp_cpp, "C++20 DAG topological max-heap Pass 1");
    m.def("pass1_heap_peel_multi_prime", &pass1_heap_peel_multi_prime_cpp, "OpenMP multi-prime Pass 1 peeling");
    m.def("peel_1d_linear_modp", &peel_1d_linear_modp_cpp, "C++20 1D linear NBC peeling + synthetic division");
}

