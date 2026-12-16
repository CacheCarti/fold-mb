// FOLD C++20 Core Engine: High-Performance Hardware-Native Kernels
// Accelerated with 128-bit modular arithmetic and OpenMP multi-threading.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <array>
#include <vector>
#include <queue>
#include <cmath>
#include <complex>
#include <algorithm>
#include <bit>
#include <tuple>
#include <utility>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;

inline uint64_t mulmod_61(uint64_t a, uint64_t b, uint64_t p) {
#if defined(__SIZEOF_INT128__)
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a % p) * (b % p)) % p);
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    uint64_t lo = _umul128(a % p, b % p, &hi);
    uint64_t rem = 0;
    _udiv128(hi, lo, p, &rem);
    return rem;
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
    int64_t num_p = static_cast<int64_t>(primes.size());
    std::vector<std::pair<std::vector<uint64_t>, std::vector<int64_t>>> results(num_p);
    #pragma omp parallel for schedule(dynamic)
    for (int64_t pi = 0; pi < num_p; ++pi) {
        results[pi] = pass1_heap_peel_modp_cpp(
            init_key, M, bits_per_entry, n_circ,
            sub_masks, bc_masks, is_affine, circ_lens,
            flat_indices, prime_flat_coeffs[pi], max_clen, primes[pi]
        );
    }
    return results;
}

struct WideArena {
    int64_t M;
    size_t cap;
    uint64_t mask;
    std::vector<uint8_t> keys;
    std::vector<uint16_t> sums;
    std::vector<uint64_t> supps;
    std::vector<int64_t> vals;
    std::vector<uint8_t> used;
    size_t count;

    WideArena(int64_t m_dim, size_t init_cap = 65536)
        : M(m_dim), cap(init_cap), mask(init_cap - 1), count(0) {
        keys.resize(cap * 64, 0);
        sums.resize(cap, 0);
        supps.resize(cap, 0);
        vals.resize(cap, 0);
        used.resize(cap, 0);
    }

    static inline uint64_t hash_bytes(const uint8_t* ptr, int64_t len) {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        for (int64_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(ptr[i]) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
        h ^= (h >> 33);
        h *= 0xFF51AFD7ED558CCDULL;
        h ^= (h >> 33);
        return h;
    }

    void rehash() {
        size_t new_cap = cap * 2;
        uint64_t new_mask = new_cap - 1;
        std::vector<uint8_t> nk(new_cap * 64, 0);
        std::vector<uint16_t> ns(new_cap, 0);
        std::vector<uint64_t> nsup(new_cap, 0);
        std::vector<int64_t> nv(new_cap, 0);
        std::vector<uint8_t> nu(new_cap, 0);
        size_t new_cnt = 0;
        for (size_t i = 0; i < cap; ++i) {
            if (used[i] && vals[i] != 0) {
                const uint8_t* kp = &keys[i * 64];
                size_t slot = static_cast<size_t>(hash_bytes(kp, M) & new_mask);
                while (nu[slot]) slot = (slot + 1) & new_mask;
                nu[slot] = 1;
                std::copy(kp, kp + M, &nk[slot * 64]);
                ns[slot] = sums[i];
                nsup[slot] = supps[i];
                nv[slot] = vals[i];
                new_cnt++;
            }
        }
        cap = new_cap;
        mask = new_mask;
        keys = std::move(nk);
        sums = std::move(ns);
        supps = std::move(nsup);
        vals = std::move(nv);
        used = std::move(nu);
        count = new_cnt;
    }

    std::pair<bool, size_t> lookup_or_insert(const uint8_t* key, uint16_t sm, uint64_t supp, int64_t add_val, int64_t p) {
        if (count * 10 >= cap * 6) rehash();
        size_t slot = static_cast<size_t>(hash_bytes(key, M) & mask);
        while (used[slot]) {
            if (std::equal(key, key + M, &keys[slot * 64])) {
                int64_t nv = vals[slot] + add_val;
                if (nv >= p) nv -= p;
                vals[slot] = nv;
                return {false, slot};
            }
            slot = (slot + 1) & mask;
        }
        used[slot] = 1;
        std::copy(key, key + M, &keys[slot * 64]);
        sums[slot] = sm;
        supps[slot] = supp;
        vals[slot] = add_val;
        count++;
        return {true, slot};
    }

    int64_t pop_val(const uint8_t* key) {
        size_t slot = static_cast<size_t>(hash_bytes(key, M) & mask);
        while (used[slot]) {
            if (std::equal(key, key + M, &keys[slot * 64])) {
                int64_t v = vals[slot];
                vals[slot] = 0;
                return v;
            }
            slot = (slot + 1) & mask;
        }
        return 0;
    }
};

std::pair<std::vector<std::vector<uint8_t>>, std::vector<int64_t>> pass1_heap_peel_wide_modp_cpp(
    const std::vector<uint8_t>& init_arr,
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
    int64_t M = static_cast<int64_t>(init_arr.size());
    WideArena ht(M, 65536);

    struct HeapItem {
        uint16_t sum;
        std::array<uint8_t, 64> key;
        bool operator<(const HeapItem& o) const {
            if (sum != o.sum) return sum < o.sum;
            return std::lexicographical_compare(key.begin(), key.end(), o.key.begin(), o.key.end());
        }
    };
    std::priority_queue<HeapItem> heap;

    HeapItem root;
    root.key.fill(0);
    uint16_t init_sum = 0;
    uint64_t init_supp = 0;
    for (int64_t i = 0; i < M; ++i) {
        root.key[i] = init_arr[i];
        init_sum += init_arr[i];
        if (init_arr[i] > 0) init_supp |= (1ULL << i);
    }
    root.sum = init_sum;
    ht.lookup_or_insert(root.key.data(), init_sum, init_supp, 1, p);
    heap.push(root);

    std::vector<std::vector<uint8_t>> leaf_keys;
    std::vector<int64_t> leaf_vals;

    while (!heap.empty()) {
        HeapItem cur = heap.top();
        heap.pop();
        int64_t coeff = ht.pop_val(cur.key.data());
        if (coeff == 0) continue;

        uint64_t supp_mask = 0;
        for (int64_t i = 0; i < M; ++i) {
            if (cur.key[i] > 0) supp_mask |= (1ULL << i);
        }

        int64_t matched_c = -1;
        for (int64_t c = 0; c < n_circ; ++c) {
            if (is_affine[c]) {
                if ((supp_mask & sub_masks[c]) == sub_masks[c]) { matched_c = c; break; }
            } else {
                if ((supp_mask & bc_masks[c]) == bc_masks[c]) { matched_c = c; break; }
            }
        }

        if (matched_c < 0) {
            leaf_keys.emplace_back(cur.key.begin(), cur.key.begin() + M);
            leaf_vals.push_back(coeff);
            continue;
        }

        int64_t c = matched_c;
        int64_t clen = circ_lens[c];
        size_t c_offset = static_cast<size_t>(c * max_clen);

        if (is_affine[c]) {
            for (int64_t k = 0; k < clen; ++k) {
                int64_t idx_i = flat_indices[c_offset + k];
                int64_t step_v = mulmod_61(coeff, flat_coeffs[c_offset + k], p);
                if (step_v == 0) continue;
                HeapItem nxt = cur;
                nxt.key[idx_i] -= 1;
                nxt.sum -= 1;
                uint64_t ns = supp_mask;
                if (nxt.key[idx_i] == 0) ns &= ~(1ULL << idx_i);
                if (ht.lookup_or_insert(nxt.key.data(), nxt.sum, ns, step_v, p).first) {
                    heap.push(nxt);
                }
            }
        } else {
            int64_t i_max = flat_indices[c_offset + clen - 1];
            for (int64_t k = 0; k < clen - 1; ++k) {
                int64_t idx_i = flat_indices[c_offset + k];
                int64_t step_v = mulmod_61(coeff, flat_coeffs[c_offset + k], p);
                if (step_v == 0) continue;
                HeapItem nxt = cur;
                nxt.key[idx_i] -= 1;
                nxt.key[i_max] += 1;
                uint64_t ns = supp_mask | (1ULL << i_max);
                if (nxt.key[idx_i] == 0) ns &= ~(1ULL << idx_i);
                if (ht.lookup_or_insert(nxt.key.data(), nxt.sum, ns, step_v, p).first) {
                    heap.push(nxt);
                }
            }
        }
    }
    return {leaf_keys, leaf_vals};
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


std::vector<int64_t> wiedemann_krylov_sequence_cpp(
    int64_t n,
    const std::vector<int64_t>& row_ptr,
    const std::vector<int64_t>& col_idx,
    const std::vector<int64_t>& vals,
    const std::vector<int64_t>& d1,
    const std::vector<int64_t>& d2,
    const std::vector<int64_t>& u_vec,
    const std::vector<int64_t>& b_tilde,
    int64_t seq_len,
    int64_t p
) {
    std::vector<int64_t> seq(seq_len, 0);
    std::vector<int64_t> cur = b_tilde;
    std::vector<int64_t> dv(n, 0);
    std::vector<int64_t> nxt(n, 0);

    for (int64_t step = 0; step < seq_len; ++step) {
        uint64_t dot_acc = 0;
        for (int64_t i = 0; i < n; ++i) {
            dot_acc = (dot_acc + mulmod_61(u_vec[i], cur[i], p)) % p;
        }
        seq[step] = static_cast<int64_t>(dot_acc);
        if (step + 1 == seq_len) break;

        for (int64_t j = 0; j < n; ++j) {
            dv[j] = mulmod_61(d2[j], cur[j], p);
        }
        #pragma omp parallel for schedule(static) if (n > 500)
        for (int64_t r = 0; r < n; ++r) {
            int64_t start = row_ptr[r];
            int64_t end = row_ptr[r + 1];
            uint64_t acc = 0;
            for (int64_t k = start; k < end; ++k) {
                acc = (acc + mulmod_61(vals[k], dv[col_idx[k]], p)) % p;
            }
            nxt[r] = static_cast<int64_t>(mulmod_61(d1[r], acc, p));
        }
        cur.swap(nxt);
    }
    return seq;
}


std::tuple<
    int,
    std::vector<int64_t>,
    std::vector<std::vector<int64_t>>,
    std::vector<std::vector<int64_t>>,
    std::vector<int64_t>,
    std::vector<std::vector<int64_t>>
>
sparse_markowitz_peel_modp_cpp(
    int64_t n_cols,
    const std::vector<std::vector<int64_t>>& row_cols_in,
    const std::vector<std::vector<int64_t>>& row_vals_in,
    const std::vector<int64_t>& rhs_in,
    int64_t p,
    int64_t max_markowitz_score = 4
) {
    int64_t n_rows = static_cast<int64_t>(row_cols_in.size());
    struct SparseRow {
        std::vector<std::pair<int64_t, int64_t>> entries;
        int64_t rhs = 0;
        bool active = false;
    };
    std::vector<SparseRow> rows(n_rows);
    std::vector<std::vector<int64_t>> col_to_rows(n_cols);
    std::vector<int64_t> col_deg(n_cols, 0);

    for (int64_t r = 0; r < n_rows; ++r) {
        size_t m = row_cols_in[r].size();
        std::vector<std::pair<int64_t, int64_t>> tmp;
        tmp.reserve(m);
        for (size_t j = 0; j < m; ++j) {
            int64_t v = row_vals_in[r][j] % p;
            if (v < 0) v += p;
            if (v != 0) tmp.push_back({row_cols_in[r][j], v});
        }
        std::sort(tmp.begin(), tmp.end());
        int64_t b = rhs_in[r] % p;
        if (b < 0) b += p;
        if (tmp.empty() && b != 0) return {-1, {}, {}, {}, {}, {}};
        if (!tmp.empty()) {
            rows[r].entries = std::move(tmp);
            rows[r].rhs = b;
            rows[r].active = true;
            for (const auto& kv : rows[r].entries) {
                col_to_rows[kv.first].push_back(r);
                col_deg[kv.first]++;
            }
        }
    }

    struct ElimStep {
        std::vector<std::pair<int64_t, int64_t>> norm_entries;
        int64_t piv_col;
        int64_t norm_rhs;
    };
    std::vector<ElimStep> eliminated;

    while (true) {
        int64_t best_r = -1, best_c = -1, best_score = max_markowitz_score + 1;
        for (int64_t r = 0; r < n_rows; ++r) {
            if (!rows[r].active) continue;
            size_t rlen = rows[r].entries.size();
            if (rlen == 0) {
                if (rows[r].rhs != 0) return {-1, {}, {}, {}, {}, {}};
                rows[r].active = false;
                continue;
            }
            if (rlen == 1) {
                best_r = r; best_c = rows[r].entries[0].first; best_score = 0;
                break;
            }
            if (rlen <= 3) {
                for (const auto& kv : rows[r].entries) {
                    int64_t sc = static_cast<int64_t>(rlen - 1) * std::max<int64_t>(0, col_deg[kv.first] - 1);
                    if (sc < best_score) {
                        best_score = sc; best_r = r; best_c = kv.first;
                    }
                }
            }
        }
        if (best_r < 0 || best_score > max_markowitz_score) break;

        rows[best_r].active = false;
        int64_t piv_val = 0;
        for (const auto& kv : rows[best_r].entries) {
            if (kv.first == best_c) { piv_val = kv.second; break; }
        }
        int64_t inv_p = invmod_61(piv_val, p);
        int64_t norm_rhs = mulmod_61(rows[best_r].rhs, inv_p, p);
        std::vector<std::pair<int64_t, int64_t>> norm_entries;
        norm_entries.reserve(rows[best_r].entries.size());
        for (const auto& kv : rows[best_r].entries) {
            col_deg[kv.first]--;
            norm_entries.push_back({kv.first, mulmod_61(kv.second, inv_p, p)});
        }

        std::vector<int64_t> affected = col_to_rows[best_c];
        for (int64_t ro : affected) {
            if (!rows[ro].active) continue;
            auto& oe = rows[ro].entries;
            auto it = std::lower_bound(oe.begin(), oe.end(), std::make_pair(best_c, int64_t(0)),
                                       [](const auto& a, const auto& b){ return a.first < b.first; });
            if (it == oe.end() || it->first != best_c) continue;
            int64_t fac = it->second;
            oe.erase(it);
            col_deg[best_c]--;

            std::vector<std::pair<int64_t, int64_t>> merged;
            merged.reserve(oe.size() + norm_entries.size());
            size_t i = 0, j = 0;
            while (i < oe.size() && j < norm_entries.size()) {
                if (norm_entries[j].first == best_c) { j++; continue; }
                if (oe[i].first < norm_entries[j].first) {
                    merged.push_back(oe[i++]);
                } else if (norm_entries[j].first < oe[i].first) {
                    int64_t sub_v = mulmod_61(fac, norm_entries[j].second, p);
                    int64_t nv = (sub_v == 0) ? 0 : (p - sub_v);
                    if (nv != 0) {
                        merged.push_back({norm_entries[j].first, nv});
                        col_to_rows[norm_entries[j].first].push_back(ro);
                        col_deg[norm_entries[j].first]++;
                    }
                    j++;
                } else {
                    int64_t sub_v = mulmod_61(fac, norm_entries[j].second, p);
                    int64_t nv = oe[i].second - sub_v;
                    if (nv < 0) nv += p;
                    if (nv != 0) merged.push_back({oe[i].first, nv});
                    else col_deg[oe[i].first]--;
                    i++; j++;
                }
            }
            while (i < oe.size()) merged.push_back(oe[i++]);
            while (j < norm_entries.size()) {
                if (norm_entries[j].first != best_c) {
                    int64_t sub_v = mulmod_61(fac, norm_entries[j].second, p);
                    int64_t nv = (sub_v == 0) ? 0 : (p - sub_v);
                    if (nv != 0) {
                        merged.push_back({norm_entries[j].first, nv});
                        col_to_rows[norm_entries[j].first].push_back(ro);
                        col_deg[norm_entries[j].first]++;
                    }
                }
                j++;
            }
            oe.swap(merged);
            int64_t sub_b = mulmod_61(fac, norm_rhs, p);
            int64_t nb = rows[ro].rhs - sub_b;
            if (nb < 0) nb += p;
            rows[ro].rhs = nb;
            if (oe.empty() && nb != 0) return {-1, {}, {}, {}, {}, {}};
            if (oe.empty() && nb == 0) rows[ro].active = false;
        }
        eliminated.push_back({std::move(norm_entries), best_c, norm_rhs});
    }
    std::vector<std::vector<int64_t>> rem_cols_out, rem_vals_out;
    std::vector<int64_t> rem_rhs_out;
    for (int64_t r = 0; r < n_rows; ++r) {
        if (rows[r].active && (!rows[r].entries.empty() || rows[r].rhs != 0)) {
            std::vector<int64_t> rc, rv;
            for (const auto& kv : rows[r].entries) { rc.push_back(kv.first); rv.push_back(kv.second); }
            rem_cols_out.push_back(std::move(rc));
            rem_vals_out.push_back(std::move(rv));
            rem_rhs_out.push_back(rows[r].rhs);
        }
    }

    if (rem_cols_out.empty()) {
        std::vector<int64_t> sol(n_cols, 0);
        for (int64_t idx = static_cast<int64_t>(eliminated.size()) - 1; idx >= 0; --idx) {
            const auto& st = eliminated[idx];
            int64_t val = st.norm_rhs;
            for (const auto& kv : st.norm_entries) {
                if (kv.first != st.piv_col) {
                    val -= mulmod_61(kv.second, sol[kv.first], p);
                    if (val < 0) val += p;
                }
            }
            sol[st.piv_col] = val % p;
        }
        return {1, sol, {}, {}, {}, {}};
    }

    std::vector<std::vector<int64_t>> elim_packed;
    elim_packed.reserve(eliminated.size());
    for (const auto& st : eliminated) {
        std::vector<int64_t> rec;
        rec.reserve(2 + 2 * st.norm_entries.size());
        rec.push_back(st.piv_col);
        rec.push_back(st.norm_rhs);
        for (const auto& kv : st.norm_entries) {
            if (kv.first != st.piv_col) {
                rec.push_back(kv.first);
                rec.push_back(kv.second);
            }
        }
        elim_packed.push_back(std::move(rec));
    }
    return {0, {}, rem_cols_out, rem_vals_out, rem_rhs_out, elim_packed};
}


std::pair<bool, std::vector<uint64_t>> f2_bitpacked_solve_cpp(
    int64_t n_cols,
    const std::vector<std::vector<uint64_t>>& row_words_in,
    const std::vector<uint64_t>& target_words_in
) {
    int64_t n_rows = static_cast<int64_t>(row_words_in.size());
    size_t n_col_words = static_cast<size_t>((n_cols + 63) / 64);
    size_t n_row_words = static_cast<size_t>((n_rows + 63) / 64);
    if (n_col_words == 0) n_col_words = 1;
    if (n_row_words == 0) n_row_words = 1;

    auto highest_bit = [](const std::vector<uint64_t>& w) -> int64_t {
        for (int64_t i = static_cast<int64_t>(w.size()) - 1; i >= 0; --i) {
            if (w[i] != 0ULL) {
                return i * 64 + static_cast<int64_t>(std::bit_width(w[i]) - 1);
            }
        }
        return -1;
    };

    std::vector<int64_t> piv_owner(n_cols + 64, -1);
    std::vector<std::vector<uint64_t>> piv_rows;
    std::vector<std::vector<uint64_t>> piv_combs;

    for (int64_t r = 0; r < n_rows; ++r) {
        std::vector<uint64_t> cur(n_col_words, 0ULL);
        for (size_t j = 0; j < std::min(n_col_words, row_words_in[r].size()); ++j) {
            cur[j] = row_words_in[r][j];
        }
        std::vector<uint64_t> comb(n_row_words, 0ULL);
        comb[static_cast<size_t>(r / 64)] |= (1ULL << (r % 64));

        while (true) {
            int64_t pb = highest_bit(cur);
            if (pb < 0) break;
            int64_t owner = piv_owner[pb];
            if (owner >= 0) {
                const auto& pr = piv_rows[owner];
                const auto& pc = piv_combs[owner];
                for (size_t j = 0; j < n_col_words; ++j) cur[j] ^= pr[j];
                for (size_t j = 0; j < n_row_words; ++j) comb[j] ^= pc[j];
            } else {
                piv_owner[pb] = static_cast<int64_t>(piv_rows.size());
                piv_rows.push_back(std::move(cur));
                piv_combs.push_back(std::move(comb));
                break;
            }
        }
    }

    std::vector<uint64_t> t_cur(n_col_words, 0ULL);
    for (size_t j = 0; j < std::min(n_col_words, target_words_in.size()); ++j) {
        t_cur[j] = target_words_in[j];
    }
    std::vector<uint64_t> t_comb(n_row_words, 0ULL);

    while (true) {
        int64_t pb = highest_bit(t_cur);
        if (pb < 0) return {true, t_comb};
        int64_t owner = piv_owner[pb];
        if (owner < 0) return {false, {}};
        const auto& pr = piv_rows[owner];
        const auto& pc = piv_combs[owner];
        for (size_t j = 0; j < n_col_words; ++j) t_cur[j] ^= pr[j];
        for (size_t j = 0; j < n_row_words; ++j) t_comb[j] ^= pc[j];
    }
}


struct MonomArena {
    std::vector<std::vector<int32_t>> monoms;
    std::vector<uint64_t> hashes;
    std::vector<uint64_t> coeffs;
    std::vector<uint8_t> in_var_lists;
    std::vector<int32_t> slots;
    size_t mask;
    size_t n_unique = 0;

    MonomArena(size_t cap_pow2 = 65536) : slots(cap_pow2, -1), mask(cap_pow2 - 1) {}

    static uint64_t hash_monom(const std::vector<int32_t>& m) {
        uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(m.size());
        for (int32_t v : m) {
            uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(v)) + 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            h ^= x ^ (x >> 31);
            h = (h << 13) | (h >> 51);
        }
        return h;
    }

    void rehash() {
        size_t new_cap = slots.size() * 2;
        size_t new_mask = new_cap - 1;
        std::vector<int32_t> new_slots(new_cap, -1);
        for (size_t id = 0; id < monoms.size(); ++id) {
            size_t s = static_cast<size_t>(hashes[id]) & new_mask;
            while (new_slots[s] >= 0) s = (s + 1) & new_mask;
            new_slots[s] = static_cast<int32_t>(id);
        }
        slots.swap(new_slots);
        mask = new_mask;
    }

    int32_t get_or_create(const std::vector<int32_t>& m) {
        if ((n_unique + 1) * 10 >= slots.size() * 6) rehash();
        uint64_t h = hash_monom(m);
        size_t s = static_cast<size_t>(h) & mask;
        while (slots[s] >= 0) {
            int32_t id = slots[s];
            if (hashes[id] == h && monoms[id] == m) return id;
            s = (s + 1) & mask;
        }
        int32_t new_id = static_cast<int32_t>(monoms.size());
        monoms.push_back(m);
        hashes.push_back(h);
        coeffs.push_back(0ULL);
        in_var_lists.push_back(0);
        slots[s] = new_id;
        n_unique++;
        return new_id;
    }
};

static std::vector<int32_t> merge_monoms_sorted(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::vector<int32_t> out;
    out.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] < b[j]) out.push_back(a[i++]);
        else if (b[j] < a[i]) out.push_back(b[j++]);
        else { out.push_back(a[i++]); j++; }
    }
    while (i < a.size()) out.push_back(a[i++]);
    while (j < b.size()) out.push_back(b[j++]);
    return out;
}

static std::tuple<bool, int64_t, int64_t> verify_dag_one_prime(
    int32_t max_var,
    const std::vector<int>& gate_ops,
    const std::vector<int32_t>& gate_out,
    const std::vector<int32_t>& gate_in0,
    const std::vector<int32_t>& gate_in1,
    const std::vector<int32_t>& a_bits,
    const std::vector<int32_t>& b_bits,
    const std::vector<int32_t>& z_bits,
    uint64_t p
) {
    MonomArena arena(65536);
    std::vector<std::vector<int32_t>> var_to_mids(static_cast<size_t>(max_var + 1));
    int64_t active_cnt = 0;
    int64_t max_active = 0;

    auto add_term = [&](const std::vector<int32_t>& m, uint64_t delta) {
        delta %= p;
        if (delta == 0ULL) return;
        int32_t id = arena.get_or_create(m);
        uint64_t old_c = arena.coeffs[id];
        uint64_t new_c = old_c + delta;
        if (new_c >= p) new_c -= p;
        arena.coeffs[id] = new_c;
        if (old_c == 0ULL && new_c != 0ULL) {
            active_cnt++;
            if (active_cnt > max_active) max_active = active_cnt;
            if (!arena.in_var_lists[id]) {
                arena.in_var_lists[id] = 1;
                for (int32_t v : arena.monoms[id]) var_to_mids[v].push_back(id);
            }
        } else if (old_c != 0ULL && new_c == 0ULL) {
            active_cnt--;
        }
    };

    uint64_t pow2 = 1ULL;
    for (size_t k = 0; k < z_bits.size(); ++k) {
        add_term({z_bits[k]}, pow2);
        pow2 <<= 1;
        if (pow2 >= p) pow2 -= p;
    }
    uint64_t pow_i = 1ULL;
    for (size_t i = 0; i < a_bits.size(); ++i) {
        uint64_t pow_ij = pow_i;
        for (size_t j = 0; j < b_bits.size(); ++j) {
            int32_t va = a_bits[i], vb = b_bits[j];
            std::vector<int32_t> m = (va == vb) ? std::vector<int32_t>{va}
                                   : ((va < vb) ? std::vector<int32_t>{va, vb} : std::vector<int32_t>{vb, va});
            add_term(m, p - (pow_ij % p));
            pow_ij <<= 1;
            if (pow_ij >= p) pow_ij -= p;
        }
        pow_i <<= 1;
        if (pow_i >= p) pow_i -= p;
    }

    std::vector<std::pair<std::vector<int32_t>, uint64_t>> q_terms;
    std::vector<std::pair<std::vector<int32_t>, uint64_t>> g_poly;
    for (int64_t gi = static_cast<int64_t>(gate_ops.size()) - 1; gi >= 0; --gi) {
        int32_t out_v = gate_out[gi];
        auto& mlist = var_to_mids[out_v];
        if (mlist.empty()) continue;

        q_terms.clear();
        for (int32_t id : mlist) {
            uint64_t c = arena.coeffs[id];
            if (c == 0ULL) continue;
            arena.coeffs[id] = 0ULL;
            arena.in_var_lists[id] = 0;
            active_cnt--;
            std::vector<int32_t> mq;
            mq.reserve(arena.monoms[id].size());
            for (int32_t v : arena.monoms[id]) {
                if (v != out_v) mq.push_back(v);
            }
            q_terms.push_back({std::move(mq), c});
        }
        mlist.clear();
        if (q_terms.empty()) continue;

        int op = gate_ops[gi];
        int32_t a = gate_in0[gi], b = gate_in1[gi];
        g_poly.clear();
        std::vector<int32_t> ab = (a == b) ? std::vector<int32_t>{a} : ((a < b) ? std::vector<int32_t>{a, b} : std::vector<int32_t>{b, a});
        if (op == 0) g_poly.push_back({{a}, 1ULL});
        else if (op == 1) { g_poly.push_back({{}, 1ULL}); g_poly.push_back({{a}, p - 1ULL}); }
        else if (op == 2) g_poly.push_back({ab, 1ULL});
        else if (op == 3) { g_poly.push_back({{}, 1ULL}); g_poly.push_back({ab, p - 1ULL}); }
        else if (op == 4 && a != b) { g_poly.push_back({{a}, 1ULL}); g_poly.push_back({{b}, 1ULL}); g_poly.push_back({ab, p - 2ULL}); }
        else if (op == 5) {
            if (a == b) g_poly.push_back({{}, 1ULL});
            else { g_poly.push_back({{}, 1ULL}); g_poly.push_back({{a}, p - 1ULL}); g_poly.push_back({{b}, p - 1ULL}); g_poly.push_back({ab, 2ULL}); }
        } else if (op == 6) {
            if (a == b) g_poly.push_back({{a}, 1ULL});
            else { g_poly.push_back({{a}, 1ULL}); g_poly.push_back({{b}, 1ULL}); g_poly.push_back({ab, p - 1ULL}); }
        } else if (op == 7) {
            if (a == b) { g_poly.push_back({{}, 1ULL}); g_poly.push_back({{a}, p - 1ULL}); }
            else { g_poly.push_back({{}, 1ULL}); g_poly.push_back({{a}, p - 1ULL}); g_poly.push_back({{b}, p - 1ULL}); g_poly.push_back({ab, 1ULL}); }
        }

        for (const auto& qt : q_terms) {
            for (const auto& gp : g_poly) {
                add_term(merge_monoms_sorted(qt.first, gp.first), mulmod_61(qt.second, gp.second, p));
            }
        }
    }

    int64_t rem_nz = 0;
    for (uint64_t c : arena.coeffs) if (c != 0ULL) rem_nz++;
    return {rem_nz == 0, rem_nz, max_active};
}

std::tuple<bool, int64_t, int64_t> verify_arithmetic_circuit_dag_cpp(
    int32_t max_var,
    const std::vector<int>& gate_ops,
    const std::vector<int32_t>& gate_out,
    const std::vector<int32_t>& gate_in0,
    const std::vector<int32_t>& gate_in1,
    const std::vector<int32_t>& a_bits,
    const std::vector<int32_t>& b_bits,
    const std::vector<int32_t>& z_bits,
    const std::vector<uint64_t>& primes
) {
    bool all_ok = true;
    int64_t max_rem = 0, max_act = 0;
    int64_t n_primes = static_cast<int64_t>(primes.size());
    #pragma omp parallel for schedule(dynamic) if (n_primes > 1)
    for (int64_t pi = 0; pi < n_primes; ++pi) {
        auto [ok, rem, act] = verify_dag_one_prime(
            max_var, gate_ops, gate_out, gate_in0, gate_in1, a_bits, b_bits, z_bits, primes[pi]
        );
        #pragma omp critical
        {
            if (!ok) all_ok = false;
            if (rem > max_rem) max_rem = rem;
            if (act > max_act) max_act = act;
        }
    }
    return {all_ok, max_rem, max_act};
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "FOLD C++20 Hardware-Native Core Acceleration Engine";
    m.def("mulmod_61", &mulmod_61, "Single-instruction 128-bit modular multiplication");
    m.def("invmod_61", &invmod_61, "Modular inverse via extended GCD");
    m.def("csr_matvec_modp", &csr_matvec_modp_cpp, "OpenMP CSR sparse matvec mod p");
    m.def("berlekamp_massey_modp", &berlekamp_massey_modp_cpp, "Berlekamp-Massey mod p");
    m.def("wiedemann_krylov_sequence", &wiedemann_krylov_sequence_cpp, "C++20 Wiedemann Krylov sequence mod p");
    m.def("sparse_markowitz_peel_modp", &sparse_markowitz_peel_modp_cpp, "C++20 Markowitz sparse solver mod p",
          py::arg("n_cols"), py::arg("row_cols"), py::arg("row_vals"), py::arg("rhs"),
          py::arg("p"), py::arg("max_markowitz_score") = 4);
    m.def("pass1_heap_peel_modp", &pass1_heap_peel_modp_cpp, "C++20 DAG topological max-heap Pass 1");
    m.def("pass1_heap_peel_wide_modp", &pass1_heap_peel_wide_modp_cpp, "C++20 wide-key (M<=64) DAG Pass 1");
    m.def("pass1_heap_peel_multi_prime", &pass1_heap_peel_multi_prime_cpp, "OpenMP multi-prime Pass 1 peeling");
    m.def("peel_1d_linear_modp", &peel_1d_linear_modp_cpp, "C++20 1D linear NBC peeling + synthetic division");
    m.def("f2_bitpacked_solve", &f2_bitpacked_solve_cpp, "C++20 64-bit word-packed F_2 Gaussian elimination");
    m.def("verify_arithmetic_circuit_dag", &verify_arithmetic_circuit_dag_cpp, "C++20 multi-prime DAG gate-cone multiplier verifier");
}

