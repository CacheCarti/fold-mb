// FOLD C++20 Core Engine: High-Performance Hardware-Native Kernels
// Accelerated with 128-bit modular arithmetic and OpenMP multi-threading.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <array>
#include <atomic>
#include <cstring>
#include <numeric>
#include <vector>
#include <map>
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

inline bool two_sq_gt_m(int64_t r, int64_t m) {
    uint64_t ur = static_cast<uint64_t>(r < 0 ? -r : r);
#if defined(__SIZEOF_INT128__)
    return (static_cast<unsigned __int128>(2) * ur * ur) > static_cast<unsigned __int128>(m);
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    uint64_t lo = _umul128(ur, ur, &hi);
    uint64_t hi2 = (hi << 1) | (lo >> 63);
    uint64_t lo2 = lo << 1;
    return (hi2 > 0) || (lo2 > static_cast<uint64_t>(m));
#else
    return ur > 1073741823ULL || (2ULL * ur * ur > static_cast<uint64_t>(m));
#endif
}

inline bool two_sq_ge_m(int64_t r, int64_t m) {
    uint64_t ur = static_cast<uint64_t>(r < 0 ? -r : r);
#if defined(__SIZEOF_INT128__)
    return (static_cast<unsigned __int128>(2) * ur * ur) >= static_cast<unsigned __int128>(m);
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    uint64_t lo = _umul128(ur, ur, &hi);
    uint64_t hi2 = (hi << 1) | (lo >> 63);
    uint64_t lo2 = lo << 1;
    return (hi2 > 0) || (lo2 >= static_cast<uint64_t>(m));
#else
    return ur > 1073741823ULL || (2ULL * ur * ur >= static_cast<uint64_t>(m));
#endif
}

inline bool wang_1prime_verify(
    int64_t val0, int64_t p0,
    int64_t val1, int64_t p1,
    int64_t& num_out, int64_t& den_out
) {
    int64_t a = val0 % p0;
    if (a < 0) a += p0;
    if (a == 0) {
        if ((val1 % p1) != 0) return false;
        num_out = 0; den_out = 1;
        return true;
    }
    int64_t r0 = p0, r1 = a;
    int64_t t0 = 0, t1 = 1;
    while (two_sq_gt_m(r1, p0)) {
        int64_t q = r0 / r1;
        int64_t nr = r0 - q * r1; r0 = r1; r1 = nr;
        int64_t nt = t0 - q * t1; t0 = t1; t1 = nt;
    }
    if (t1 < 0) { r1 = -r1; t1 = -t1; }
    int64_t abs_r1 = r1 < 0 ? -r1 : r1;
    if (t1 == 0 || two_sq_ge_m(t1, p0) || std::gcd(abs_r1, t1) != 1) {
        return false;
    }
    int64_t t1_mod = t1 % p1;
    if (t1_mod == 0) return false;
    int64_t v1 = val1 % p1;
    if (v1 < 0) v1 += p1;
    int64_t lhs = r1 % p1;
    if (lhs < 0) lhs += p1;
    int64_t rhs = static_cast<int64_t>(mulmod_61(static_cast<uint64_t>(v1), static_cast<uint64_t>(t1_mod), static_cast<uint64_t>(p1)));
    if (lhs != rhs) return false;
    num_out = r1;
    den_out = t1;
    return true;
}

std::tuple<bool, std::vector<uint64_t>, std::vector<int64_t>, std::vector<int64_t>>
pass1_heap_peel_2prime_wang_cpp(
    uint64_t init_key,
    int64_t M,
    int64_t bits_per_entry,
    int64_t n_circ,
    const std::vector<uint64_t>& sub_masks,
    const std::vector<uint64_t>& bc_masks,
    const std::vector<uint8_t>& is_affine,
    const std::vector<int64_t>& circ_lens,
    const std::vector<int64_t>& flat_indices,
    const std::vector<int64_t>& flat_coeffs_0,
    const std::vector<int64_t>& flat_coeffs_1,
    int64_t max_clen,
    int64_t p0,
    int64_t p1
) {
    std::pair<std::vector<uint64_t>, std::vector<int64_t>> r0, r1;
    #pragma omp parallel for schedule(static)
    for (int64_t pi = 0; pi < 2; ++pi) {
        if (pi == 0) {
            r0 = pass1_heap_peel_modp_cpp(
                init_key, M, bits_per_entry, n_circ, sub_masks, bc_masks,
                is_affine, circ_lens, flat_indices, flat_coeffs_0, max_clen, p0
            );
        } else {
            r1 = pass1_heap_peel_modp_cpp(
                init_key, M, bits_per_entry, n_circ, sub_masks, bc_masks,
                is_affine, circ_lens, flat_indices, flat_coeffs_1, max_clen, p1
            );
        }
    }

    // Two-pointer merge over descending leaf keys
    std::vector<uint64_t> m_keys;
    std::vector<int64_t> m_v0, m_v1;
    size_t n0 = r0.first.size(), n1 = r1.first.size();
    m_keys.reserve(std::max(n0, n1));
    m_v0.reserve(std::max(n0, n1));
    m_v1.reserve(std::max(n0, n1));
    size_t i = 0, j = 0;
    while (i < n0 || j < n1) {
        if (j >= n1 || (i < n0 && r0.first[i] > r1.first[j])) {
            m_keys.push_back(r0.first[i]); m_v0.push_back(r0.second[i]); m_v1.push_back(0);
            i++;
        } else if (i >= n0 || r1.first[j] > r0.first[i]) {
            m_keys.push_back(r1.first[j]); m_v0.push_back(0); m_v1.push_back(r1.second[j]);
            j++;
        } else {
            m_keys.push_back(r0.first[i]); m_v0.push_back(r0.second[i]); m_v1.push_back(r1.second[j]);
            i++; j++;
        }
    }

    int64_t n_tot = static_cast<int64_t>(m_keys.size());
    std::vector<int64_t> nums(n_tot, 0), dens(n_tot, 1);
    std::atomic<bool> all_ok{true};
    #pragma omp parallel for schedule(static) if (n_tot > 256)
    for (int64_t k = 0; k < n_tot; ++k) {
        if (!all_ok.load(std::memory_order_relaxed)) continue;
        int64_t num_v = 0, den_v = 1;
        if (!wang_1prime_verify(m_v0[k], p0, m_v1[k], p1, num_v, den_v)) {
            all_ok.store(false, std::memory_order_relaxed);
        } else {
            nums[k] = num_v;
            dens[k] = den_v;
        }
    }
    if (!all_ok.load()) return {false, {}, {}, {}};

    std::vector<uint64_t> out_k;
    std::vector<int64_t> out_n, out_d;
    out_k.reserve(n_tot); out_n.reserve(n_tot); out_d.reserve(n_tot);
    for (int64_t k = 0; k < n_tot; ++k) {
        if (nums[k] != 0) {
            out_k.push_back(m_keys[k]);
            out_n.push_back(nums[k]);
            out_d.push_back(dens[k]);
        }
    }
    return {true, std::move(out_k), std::move(out_n), std::move(out_d)};
}

struct WideArena {
    int64_t M;
    size_t cap;
    uint64_t mask;
    std::vector<int32_t> slots;
    std::vector<uint8_t> keys;
    std::vector<uint16_t> sums;
    std::vector<uint64_t> supps;
    std::vector<int64_t> vals;
    size_t num_entries;

    WideArena(int64_t m_dim, size_t init_cap = 65536)
        : M(m_dim), cap(init_cap), mask(init_cap - 1), num_entries(0) {
        slots.assign(cap, -1);
        keys.reserve(init_cap * 64);
        sums.reserve(init_cap);
        supps.reserve(init_cap);
        vals.reserve(init_cap);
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
        std::vector<int32_t> nslots(new_cap, -1);
        for (size_t id = 0; id < num_entries; ++id) {
            if (vals[id] == 0) continue;
            const uint8_t* kp = &keys[id * 64];
            size_t slot = static_cast<size_t>(hash_bytes(kp, M) & new_mask);
            while (nslots[slot] >= 0) slot = (slot + 1) & new_mask;
            nslots[slot] = static_cast<int32_t>(id);
        }
        cap = new_cap;
        mask = new_mask;
        slots = std::move(nslots);
    }

    std::pair<bool, uint32_t> lookup_or_insert(const uint8_t* key, uint16_t sm, uint64_t supp, int64_t add_val, int64_t p) {
        if (num_entries * 10 >= cap * 6) rehash();
        size_t slot = static_cast<size_t>(hash_bytes(key, M) & mask);
        while (slots[slot] >= 0) {
            int32_t id = slots[slot];
            if (std::memcmp(key, &keys[static_cast<size_t>(id) * 64], static_cast<size_t>(M)) == 0) {
                int64_t nv = vals[id] + add_val;
                if (nv >= p) nv -= p;
                vals[id] = nv;
                return {false, static_cast<uint32_t>(id)};
            }
            slot = (slot + 1) & mask;
        }
        uint32_t new_id = static_cast<uint32_t>(num_entries);
        num_entries++;
        keys.resize(num_entries * 64, 0);
        std::memcpy(&keys[static_cast<size_t>(new_id) * 64], key, static_cast<size_t>(M));
        sums.push_back(sm);
        supps.push_back(supp);
        vals.push_back(add_val);
        slots[slot] = static_cast<int32_t>(new_id);
        return {true, new_id};
    }

    int64_t pop_val_id(uint32_t id) {
        int64_t v = vals[id];
        vals[id] = 0;
        return v;
    }
};

struct WideHeapCmp {
    const WideArena* arena;
    int64_t M;
    bool operator()(uint32_t a, uint32_t b) const {
        if (arena->sums[a] != arena->sums[b]) return arena->sums[a] < arena->sums[b];
        return std::memcmp(&arena->keys[static_cast<size_t>(a) * 64],
                           &arena->keys[static_cast<size_t>(b) * 64],
                           static_cast<size_t>(M)) < 0;
    }
};

std::pair<std::vector<uint8_t>, std::vector<int64_t>> pass1_heap_peel_wide_flat_cpp(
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
    WideHeapCmp cmp{&ht, M};
    std::priority_queue<uint32_t, std::vector<uint32_t>, WideHeapCmp> heap(cmp);

    std::array<uint8_t, 64> tmp_key{};
    uint16_t init_sum = 0;
    uint64_t init_supp = 0;
    for (int64_t i = 0; i < M; ++i) {
        tmp_key[i] = init_arr[i];
        init_sum += init_arr[i];
        if (init_arr[i] > 0) init_supp |= (1ULL << i);
    }
    auto [_, root_id] = ht.lookup_or_insert(tmp_key.data(), init_sum, init_supp, 1, p);
    heap.push(root_id);

    std::vector<uint8_t> leaf_flat;
    std::vector<int64_t> leaf_vals;

    while (!heap.empty()) {
        uint32_t cur_id = heap.top();
        heap.pop();
        int64_t coeff = ht.pop_val_id(cur_id);
        if (coeff == 0) continue;

        uint64_t supp_mask = ht.supps[cur_id];
        int64_t matched_c = -1;
        for (int64_t c = 0; c < n_circ; ++c) {
            if (is_affine[c]) {
                if ((supp_mask & sub_masks[c]) == sub_masks[c]) { matched_c = c; break; }
            } else {
                if ((supp_mask & bc_masks[c]) == bc_masks[c]) { matched_c = c; break; }
            }
        }

        if (matched_c < 0) {
            const uint8_t* kp = &ht.keys[static_cast<size_t>(cur_id) * 64];
            leaf_flat.insert(leaf_flat.end(), kp, kp + M);
            leaf_vals.push_back(coeff);
            continue;
        }

        uint16_t cur_sum = ht.sums[cur_id];
        std::memcpy(tmp_key.data(), &ht.keys[static_cast<size_t>(cur_id) * 64], static_cast<size_t>(M));
        int64_t c = matched_c;
        int64_t clen = circ_lens[c];
        size_t c_offset = static_cast<size_t>(c * max_clen);

        if (is_affine[c]) {
            for (int64_t k = 0; k < clen; ++k) {
                int64_t idx_i = flat_indices[c_offset + k];
                int64_t step_v = mulmod_61(coeff, flat_coeffs[c_offset + k], p);
                if (step_v == 0) continue;
                tmp_key[idx_i] -= 1;
                uint64_t ns = (tmp_key[idx_i] == 0) ? (supp_mask & ~(1ULL << idx_i)) : supp_mask;
                auto res = ht.lookup_or_insert(tmp_key.data(), cur_sum - 1, ns, step_v, p);
                if (res.first) heap.push(res.second);
                tmp_key[idx_i] += 1;
            }
        } else {
            int64_t i_max = flat_indices[c_offset + clen - 1];
            for (int64_t k = 0; k < clen - 1; ++k) {
                int64_t idx_i = flat_indices[c_offset + k];
                int64_t step_v = mulmod_61(coeff, flat_coeffs[c_offset + k], p);
                if (step_v == 0) continue;
                tmp_key[idx_i] -= 1;
                tmp_key[i_max] += 1;
                uint64_t ns = (supp_mask | (1ULL << i_max));
                if (tmp_key[idx_i] == 0) ns &= ~(1ULL << idx_i);
                auto res = ht.lookup_or_insert(tmp_key.data(), cur_sum, ns, step_v, p);
                if (res.first) heap.push(res.second);
                tmp_key[idx_i] += 1;
                tmp_key[i_max] -= 1;
            }
        }
    }
    return {leaf_flat, leaf_vals};
}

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
    auto [flat, vals] = pass1_heap_peel_wide_flat_cpp(
        init_arr, n_circ, sub_masks, bc_masks, is_affine, circ_lens,
        flat_indices, flat_coeffs, max_clen, p
    );
    size_t M = init_arr.size();
    std::vector<std::vector<uint8_t>> keys;
    keys.reserve(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        keys.emplace_back(flat.begin() + i * M, flat.begin() + (i + 1) * M);
    }
    return {keys, vals};
}

std::tuple<bool, std::vector<uint8_t>, std::vector<int64_t>, std::vector<int64_t>>
pass1_heap_peel_wide_2prime_wang_cpp(
    const std::vector<uint8_t>& init_arr,
    int64_t n_circ,
    const std::vector<uint64_t>& sub_masks,
    const std::vector<uint64_t>& bc_masks,
    const std::vector<uint8_t>& is_affine,
    const std::vector<int64_t>& circ_lens,
    const std::vector<int64_t>& flat_indices,
    const std::vector<int64_t>& flat_coeffs_0,
    const std::vector<int64_t>& flat_coeffs_1,
    int64_t max_clen,
    int64_t p0,
    int64_t p1
) {
    size_t M = init_arr.size();
    std::pair<std::vector<uint8_t>, std::vector<int64_t>> r0, r1;
    #pragma omp parallel for schedule(static)
    for (int64_t pi = 0; pi < 2; ++pi) {
        if (pi == 0) {
            r0 = pass1_heap_peel_wide_flat_cpp(
                init_arr, n_circ, sub_masks, bc_masks, is_affine, circ_lens,
                flat_indices, flat_coeffs_0, max_clen, p0
            );
        } else {
            r1 = pass1_heap_peel_wide_flat_cpp(
                init_arr, n_circ, sub_masks, bc_masks, is_affine, circ_lens,
                flat_indices, flat_coeffs_1, max_clen, p1
            );
        }
    }

    auto cmp_desc = [&](const uint8_t* a, const uint8_t* b) -> int {
        uint16_t sa = 0, sb = 0;
        for (size_t idx = 0; idx < M; ++idx) { sa += a[idx]; sb += b[idx]; }
        if (sa != sb) return (sa > sb) ? 1 : -1;
        int c = std::memcmp(a, b, M);
        if (c != 0) return (c > 0) ? 1 : -1;
        return 0;
    };

    size_t n0 = r0.second.size(), n1 = r1.second.size();
    std::vector<uint8_t> m_flat;
    std::vector<int64_t> m_v0, m_v1;
    m_flat.reserve(std::max(n0, n1) * M);
    m_v0.reserve(std::max(n0, n1));
    m_v1.reserve(std::max(n0, n1));
    size_t i = 0, j = 0;
    while (i < n0 || j < n1) {
        int dir = 0;
        if (j >= n1) dir = 1;
        else if (i >= n0) dir = -1;
        else dir = cmp_desc(&r0.first[i * M], &r1.first[j * M]);

        if (dir > 0) {
            const uint8_t* kp = &r0.first[i * M];
            m_flat.insert(m_flat.end(), kp, kp + M);
            m_v0.push_back(r0.second[i]); m_v1.push_back(0);
            i++;
        } else if (dir < 0) {
            const uint8_t* kp = &r1.first[j * M];
            m_flat.insert(m_flat.end(), kp, kp + M);
            m_v0.push_back(0); m_v1.push_back(r1.second[j]);
            j++;
        } else {
            const uint8_t* kp = &r0.first[i * M];
            m_flat.insert(m_flat.end(), kp, kp + M);
            m_v0.push_back(r0.second[i]); m_v1.push_back(r1.second[j]);
            i++; j++;
        }
    }

    int64_t n_tot = static_cast<int64_t>(m_v0.size());
    std::vector<int64_t> nums(n_tot, 0), dens(n_tot, 1);
    std::atomic<bool> all_ok{true};
    #pragma omp parallel for schedule(static) if (n_tot > 256)
    for (int64_t k = 0; k < n_tot; ++k) {
        if (!all_ok.load(std::memory_order_relaxed)) continue;
        int64_t num_v = 0, den_v = 1;
        if (!wang_1prime_verify(m_v0[k], p0, m_v1[k], p1, num_v, den_v)) {
            all_ok.store(false, std::memory_order_relaxed);
        } else {
            nums[k] = num_v;
            dens[k] = den_v;
        }
    }
    if (!all_ok.load()) return {false, {}, {}, {}};

    std::vector<uint8_t> out_flat;
    std::vector<int64_t> out_n, out_d;
    out_flat.reserve(n_tot * M); out_n.reserve(n_tot); out_d.reserve(n_tot);
    for (int64_t k = 0; k < n_tot; ++k) {
        if (nums[k] != 0) {
            const uint8_t* kp = &m_flat[static_cast<size_t>(k) * M];
            out_flat.insert(out_flat.end(), kp, kp + M);
            out_n.push_back(nums[k]);
            out_d.push_back(dens[k]);
        }
    }
    return {true, std::move(out_flat), std::move(out_n), std::move(out_d)};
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
struct Monom16 {
    std::array<uint8_t, 16> e{};
    bool operator==(const Monom16& o) const { return e == o.e; }
    bool operator<(const Monom16& o) const { return e < o.e; }
};

using PolyModP = std::vector<std::pair<Monom16, uint64_t>>;

static PolyModP poly_normalize_modp(PolyModP terms, uint64_t p) {
    if (terms.empty()) return terms;
    std::sort(terms.begin(), terms.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    PolyModP out;
    out.reserve(terms.size());
    for (size_t i = 0; i < terms.size(); ) {
        uint64_t acc = terms[i].second % p;
        size_t j = i + 1;
        while (j < terms.size() && terms[j].first == terms[i].first) {
            acc += terms[j].second % p;
            if (acc >= p) acc -= p;
            ++j;
        }
        if (acc != 0ULL) out.push_back({terms[i].first, acc});
        i = j;
    }
    return out;
}

static PolyModP poly_add_modp(const PolyModP& a, const PolyModP& b, uint64_t p) {
    PolyModP out;
    out.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i].first < b[j].first) out.push_back(a[i++]);
        else if (b[j].first < a[i].first) out.push_back(b[j++]);
        else {
            uint64_t s = a[i].second + b[j].second;
            if (s >= p) s -= p;
            if (s != 0ULL) out.push_back({a[i].first, s});
            ++i; ++j;
        }
    }
    while (i < a.size()) out.push_back(a[i++]);
    while (j < b.size()) out.push_back(b[j++]);
    return out;
}

static PolyModP poly_scale_modp(const PolyModP& a, uint64_t s, uint64_t p) {
    s %= p;
    if (s == 0ULL || a.empty()) return {};
    if (s == 1ULL) return a;
    PolyModP out;
    out.reserve(a.size());
    for (const auto& kv : a) {
        uint64_t c = mulmod_61(kv.second, s, p);
        if (c != 0ULL) out.push_back({kv.first, c});
    }
    return out;
}

static PolyModP poly_mul_modp(const PolyModP& a, const PolyModP& b, uint64_t p) {
    if (a.empty() || b.empty()) return {};
    PolyModP raw;
    raw.reserve(a.size() * b.size());
    for (const auto& ka : a) {
        for (const auto& kb : b) {
            Monom16 m{};
            for (size_t d = 0; d < 16; ++d) m.e[d] = static_cast<uint8_t>(ka.first.e[d] + kb.first.e[d]);
            raw.push_back({m, mulmod_61(ka.second, kb.second, p)});
        }
    }
    return poly_normalize_modp(std::move(raw), p);
}

static PolyModP poly_compose_linear_modp(
    const PolyModP& poly,
    const std::vector<PolyModP>& z_charts,
    int r,
    uint64_t p
) {
    if (poly.empty()) return {};
    std::vector<uint8_t> max_deg(static_cast<size_t>(r), 0);
    for (const auto& kv : poly) {
        for (int j = 0; j < r; ++j) {
            if (kv.first.e[j] > max_deg[j]) max_deg[j] = kv.first.e[j];
        }
    }
    std::vector<std::vector<PolyModP>> pow_tab(static_cast<size_t>(r));
    Monom16 zero_m{};
    PolyModP one_p = {{zero_m, 1ULL}};
    for (int j = 0; j < r; ++j) {
        pow_tab[j].resize(static_cast<size_t>(max_deg[j]) + 1);
        pow_tab[j][0] = one_p;
        if (max_deg[j] >= 1) pow_tab[j][1] = z_charts[j];
        for (int d = 2; d <= max_deg[j]; ++d) {
            pow_tab[j][d] = poly_mul_modp(pow_tab[j][d - 1], z_charts[j], p);
        }
    }
    PolyModP acc;
    for (const auto& kv : poly) {
        PolyModP term = {{zero_m, kv.second}};
        for (int j = 0; j < r; ++j) {
            uint8_t pw = kv.first.e[j];
            if (pw > 0) term = poly_mul_modp(term, pow_tab[j][pw], p);
        }
        acc = poly_add_modp(acc, term, p);
    }
    return acc;
}

struct Pass2ChartModP {
    std::vector<int> comp_indices;
    std::vector<uint8_t> is_comp;
    std::vector<PolyModP> z_charts;
};

static bool build_chart_modp(
    int r,
    const std::vector<int>& supp,
    const std::vector<int64_t>& normals_flat,
    const std::vector<uint64_t>& consts_modp,
    uint64_t p,
    Pass2ChartModP& out_ch
) {
    int k = static_cast<int>(supp.size());
    out_ch.is_comp.assign(static_cast<size_t>(r), 0);
    out_ch.comp_indices.clear();
    if (k < r) {
        std::vector<std::vector<uint64_t>> mat(static_cast<size_t>(k), std::vector<uint64_t>(static_cast<size_t>(r), 0));
        for (int row = 0; row < k; ++row) {
            int si = supp[row];
            for (int col = 0; col < r; ++col) {
                int64_t v = normals_flat[static_cast<size_t>(si) * r + (r - 1 - col)] % static_cast<int64_t>(p);
                if (v < 0) v += static_cast<int64_t>(p);
                mat[row][col] = static_cast<uint64_t>(v);
            }
        }
        std::vector<uint8_t> is_piv(static_cast<size_t>(r), 0);
        int pr = 0;
        for (int col = 0; col < r && pr < k; ++col) {
            int piv = -1;
            for (int r2 = pr; r2 < k; ++r2) {
                if (mat[r2][col] != 0ULL) { piv = r2; break; }
            }
            if (piv < 0) continue;
            if (piv != pr) std::swap(mat[pr], mat[piv]);
            uint64_t inv_p = static_cast<uint64_t>(invmod_61(static_cast<int64_t>(mat[pr][col]), static_cast<int64_t>(p)));
            for (int c = col; c < r; ++c) mat[pr][c] = mulmod_61(mat[pr][c], inv_p, p);
            for (int r2 = 0; r2 < k; ++r2) {
                if (r2 != pr && mat[r2][col] != 0ULL) {
                    uint64_t fac = mat[r2][col];
                    for (int c = col; c < r; ++c) {
                        uint64_t sub = mulmod_61(fac, mat[pr][c], p);
                        mat[r2][c] = (mat[r2][c] >= sub) ? (mat[r2][c] - sub) : (mat[r2][c] + p - sub);
                    }
                }
            }
            is_piv[r - 1 - col] = 1;
            ++pr;
        }
        if (pr != k) return false;
        for (int j = 0; j < r; ++j) {
            if (!is_piv[j]) {
                out_ch.comp_indices.push_back(j);
                out_ch.is_comp[j] = 1;
            }
        }
    }

    std::vector<std::vector<uint64_t>> aug(static_cast<size_t>(r), std::vector<uint64_t>(static_cast<size_t>(2 * r), 0));
    for (int row = 0; row < k; ++row) {
        int si = supp[row];
        for (int col = 0; col < r; ++col) {
            int64_t v = normals_flat[static_cast<size_t>(si) * r + col] % static_cast<int64_t>(p);
            if (v < 0) v += static_cast<int64_t>(p);
            aug[row][col] = static_cast<uint64_t>(v);
        }
        aug[row][r + row] = 1ULL;
    }
    for (size_t b = 0; b < out_ch.comp_indices.size(); ++b) {
        int row = k + static_cast<int>(b);
        aug[row][out_ch.comp_indices[b]] = 1ULL;
        aug[row][r + row] = 1ULL;
    }
    for (int col = 0; col < r; ++col) {
        int piv = -1;
        for (int r2 = col; r2 < r; ++r2) {
            if (aug[r2][col] != 0ULL) { piv = r2; break; }
        }
        if (piv < 0) return false;
        if (piv != col) std::swap(aug[col], aug[piv]);
        uint64_t inv_p = static_cast<uint64_t>(invmod_61(static_cast<int64_t>(aug[col][col]), static_cast<int64_t>(p)));
        for (int c = 0; c < 2 * r; ++c) aug[col][c] = mulmod_61(aug[col][c], inv_p, p);
        for (int r2 = 0; r2 < r; ++r2) {
            if (r2 != col && aug[r2][col] != 0ULL) {
                uint64_t fac = aug[r2][col];
                for (int c = 0; c < 2 * r; ++c) {
                    uint64_t sub = mulmod_61(fac, aug[col][c], p);
                    aug[r2][c] = (aug[r2][c] >= sub) ? (aug[r2][c] - sub) : (aug[r2][c] + p - sub);
                }
            }
        }
    }

    std::vector<PolyModP> rhs(static_cast<size_t>(r));
    Monom16 zero_m{};
    for (int s = 0; s < k; ++s) {
        PolyModP rp;
        Monom16 um{}; um.e[s] = 1;
        rp.push_back({um, 1ULL});
        uint64_t cs = consts_modp[supp[s]];
        if (cs != 0ULL) rp.push_back({zero_m, (p - cs) % p});
        rhs[s] = poly_normalize_modp(std::move(rp), p);
    }
    for (size_t b = 0; b < out_ch.comp_indices.size(); ++b) {
        Monom16 cm{}; cm.e[k + b] = 1;
        rhs[k + b] = {{cm, 1ULL}};
    }
    out_ch.z_charts.resize(static_cast<size_t>(r));
    for (int j = 0; j < r; ++j) {
        PolyModP zj;
        for (int col = 0; col < r; ++col) {
            uint64_t cij = aug[j][r + col];
            if (cij != 0ULL) zj = poly_add_modp(zj, poly_scale_modp(rhs[col], cij, p), p);
        }
        out_ch.z_charts[j] = std::move(zj);
    }
    return true;
}

using NBCKey = std::pair<std::vector<int>, std::vector<int>>;

static bool pass2_canonicalize_one_prime(
    int r,
    int M,
    const std::vector<int64_t>& normals_flat,
    const std::vector<int64_t>& const_nums,
    const std::vector<int64_t>& const_dens,
    const std::vector<uint8_t>& num_exps_flat,
    const std::vector<int64_t>& num_nums,
    const std::vector<int64_t>& num_dens,
    const std::vector<uint8_t>& nbc_exps_flat,
    const std::vector<int64_t>& nbc_nums,
    const std::vector<int64_t>& nbc_dens,
    uint64_t p,
    std::map<NBCKey, PolyModP>& out_map
) {
    auto rat_modp = [&](int64_t num, int64_t den, bool& ok) -> uint64_t {
        int64_t d = den % static_cast<int64_t>(p);
        if (d < 0) d += static_cast<int64_t>(p);
        if (d == 0) { ok = false; return 0ULL; }
        int64_t n = num % static_cast<int64_t>(p);
        if (n < 0) n += static_cast<int64_t>(p);
        return mulmod_61(static_cast<uint64_t>(n), static_cast<uint64_t>(invmod_61(d, static_cast<int64_t>(p))), p);
    };

    bool ok = true;
    std::vector<uint64_t> consts_modp(static_cast<size_t>(M));
    std::vector<PolyModP> exprs_mod(static_cast<size_t>(M));
    Monom16 zero_m{};
    for (int i = 0; i < M; ++i) {
        consts_modp[i] = rat_modp(const_nums[i], const_dens[i], ok);
        if (!ok) return false;
        PolyModP ep;
        if (consts_modp[i] != 0ULL) ep.push_back({zero_m, consts_modp[i]});
        for (int j = 0; j < r; ++j) {
            int64_t nv = normals_flat[static_cast<size_t>(i) * r + j] % static_cast<int64_t>(p);
            if (nv < 0) nv += static_cast<int64_t>(p);
            if (nv != 0) {
                Monom16 zm{}; zm.e[j] = 1;
                ep.push_back({zm, static_cast<uint64_t>(nv)});
            }
        }
        exprs_mod[i] = poly_normalize_modp(std::move(ep), p);
    }

    PolyModP num_mod;
    size_t n_num_terms = num_nums.size();
    num_mod.reserve(n_num_terms);
    for (size_t t = 0; t < n_num_terms; ++t) {
        uint64_t cv = rat_modp(num_nums[t], num_dens[t], ok);
        if (!ok) return false;
        if (cv != 0ULL) {
            Monom16 m{};
            for (int j = 0; j < r; ++j) m.e[j] = num_exps_flat[t * r + j];
            num_mod.push_back({m, cv});
        }
    }
    num_mod = poly_normalize_modp(std::move(num_mod), p);

    std::map<std::vector<int>, std::vector<std::pair<std::vector<int>, uint64_t>>> by_supp;
    size_t n_nbc = nbc_nums.size();
    for (size_t t = 0; t < n_nbc; ++t) {
        uint64_t bc = rat_modp(nbc_nums[t], nbc_dens[t], ok);
        if (!ok) return false;
        if (bc == 0ULL) continue;
        std::vector<int> supp, pows;
        for (int i = 0; i < M; ++i) {
            uint8_t pw = nbc_exps_flat[t * M + i];
            if (pw > 0) { supp.push_back(i); pows.push_back(static_cast<int>(pw)); }
        }
        by_supp[supp].push_back({std::move(pows), bc});
    }

    std::map<std::vector<int>, Pass2ChartModP> chart_cache;
    auto get_chart = [&](const std::vector<int>& s) -> const Pass2ChartModP* {
        auto it = chart_cache.find(s);
        if (it != chart_cache.end()) return &it->second;
        Pass2ChartModP ch;
        if (!build_chart_modp(r, s, normals_flat, consts_modp, p, ch)) return nullptr;
        auto [ins_it, _] = chart_cache.emplace(s, std::move(ch));
        return &ins_it->second;
    };

    std::map<std::vector<std::pair<int, int>>, PolyModP> leftover_cache;
    auto get_leftover = [&](const std::vector<std::pair<int, int>>& lkey) -> const PolyModP& {
        auto it = leftover_cache.find(lkey);
        if (it != leftover_cache.end()) return it->second;
        PolyModP lp = {{zero_m, 1ULL}};
        for (const auto& [il, pw] : lkey) {
            for (int q = 0; q < pw; ++q) lp = poly_mul_modp(lp, exprs_mod[il], p);
        }
        auto [ins_it, _] = leftover_cache.emplace(lkey, std::move(lp));
        return ins_it->second;
    };

    out_map.clear();
    auto accum_key = [&](const NBCKey& k, const PolyModP& poly) {
        if (poly.empty()) return;
        auto it = out_map.find(k);
        if (it == out_map.end()) out_map.emplace(k, poly);
        else {
            it->second = poly_add_modp(it->second, poly, p);
            if (it->second.empty()) out_map.erase(it);
        }
    };

    for (const auto& [supp, states] : by_supp) {
        if (supp.empty()) {
            uint64_t tot_c = 0ULL;
            for (const auto& [_, bc] : states) { tot_c += bc; if (tot_c >= p) tot_c -= p; }
            accum_key({{}, {}}, poly_scale_modp(num_mod, tot_c, p));
            continue;
        }
        const Pass2ChartModP* ch = get_chart(supp);
        if (!ch) return false;
        int k_len = static_cast<int>(supp.size());
        PolyModP p_in_u = poly_compose_linear_modp(num_mod, ch->z_charts, r, p);
        std::map<std::vector<uint8_t>, PolyModP> u_terms;
        for (const auto& kv : p_in_u) {
            std::vector<uint8_t> um(kv.first.e.begin(), kv.first.e.begin() + k_len);
            Monom16 fm{};
            for (size_t b = 0; b < ch->comp_indices.size(); ++b) {
                fm.e[ch->comp_indices[b]] = kv.first.e[k_len + b];
            }
            u_terms[um].push_back({fm, kv.second});
        }
        for (auto& [_, fp] : u_terms) fp = poly_normalize_modp(std::move(fp), p);

        std::map<std::pair<NBCKey, std::vector<std::pair<int, int>>>, PolyModP> grouped;
        for (const auto& [pows, bc] : states) {
            for (const auto& [um, qpoly] : u_terms) {
                std::vector<int> ns, np;
                std::vector<std::pair<int, int>> lkey;
                for (int s = 0; s < k_len; ++s) {
                    int net = pows[s] - static_cast<int>(um[s]);
                    if (net > 0) { ns.push_back(supp[s]); np.push_back(net); }
                    else if (net < 0) lkey.push_back({supp[s], -net});
                }
                auto& gp = grouped[{{std::move(ns), std::move(np)}, std::move(lkey)}];
                gp = poly_add_modp(gp, poly_scale_modp(qpoly, bc, p), p);
            }
        }
        for (const auto& [gk, gpoly] : grouped) {
            if (!gpoly.empty()) accum_key(gk.first, poly_mul_modp(gpoly, get_leftover(gk.second), p));
        }
    }

    for (int k_len = r - 1; k_len >= 1; --k_len) {
        while (true) {
            NBCKey best_k;
            int best_sum = -1;
            bool found = false;
            for (const auto& [key, nf] : out_map) {
                if (static_cast<int>(key.first.size()) != k_len) continue;
                const Pass2ChartModP* ch = get_chart(key.first);
                if (!ch) return false;
                bool needs_canon = false;
                for (const auto& kv : nf) {
                    for (int j = 0; j < r; ++j) {
                        if (!ch->is_comp[j] && kv.first.e[j] > 0) { needs_canon = true; break; }
                    }
                    if (needs_canon) break;
                }
                if (needs_canon) {
                    int sm = 0;
                    for (int pw : key.second) sm += pw;
                    if (!found || sm > best_sum || (sm == best_sum && key > best_k)) {
                        best_k = key; best_sum = sm; found = true;
                    }
                }
            }
            if (!found) break;
            PolyModP nf = std::move(out_map[best_k]);
            out_map.erase(best_k);
            const Pass2ChartModP* ch = get_chart(best_k.first);
            PolyModP nc = poly_compose_linear_modp(nf, ch->z_charts, r, p);
            std::map<std::vector<uint8_t>, PolyModP> by_u;
            for (const auto& kv : nc) {
                std::vector<uint8_t> um(kv.first.e.begin(), kv.first.e.begin() + k_len);
                Monom16 fm{};
                for (size_t b = 0; b < ch->comp_indices.size(); ++b) {
                    fm.e[ch->comp_indices[b]] = kv.first.e[k_len + b];
                }
                by_u[um].push_back({fm, kv.second});
            }
            for (auto& [um, fp] : by_u) {
                fp = poly_normalize_modp(std::move(fp), p);
                std::vector<int> ns, np;
                std::vector<std::pair<int, int>> lkey;
                for (int s = 0; s < k_len; ++s) {
                    int net = best_k.second[s] - static_cast<int>(um[s]);
                    if (net > 0) { ns.push_back(best_k.first[s]); np.push_back(net); }
                    else if (net < 0) lkey.push_back({best_k.first[s], -net});
                }
                accum_key({std::move(ns), std::move(np)}, poly_mul_modp(fp, get_leftover(lkey), p));
            }
        }
    }
    return true;
}

std::tuple<
    bool,
    std::vector<std::vector<int>>,
    std::vector<std::vector<int>>,
    std::vector<uint8_t>,
    std::vector<int64_t>,
    std::vector<int64_t>,
    std::vector<int64_t>
>
pass2_canonicalize_3prime_wang_cpp(
    int r,
    int M,
    const std::vector<int64_t>& normals_flat,
    const std::vector<int64_t>& const_nums,
    const std::vector<int64_t>& const_dens,
    const std::vector<uint8_t>& num_exps_flat,
    const std::vector<int64_t>& num_nums,
    const std::vector<int64_t>& num_dens,
    const std::vector<uint8_t>& nbc_exps_flat,
    const std::vector<int64_t>& nbc_nums,
    const std::vector<int64_t>& nbc_dens,
    uint64_t p0,
    uint64_t p1,
    uint64_t p_ver
) {
    if (r <= 0 || r > 16 || M <= 0 || M > 64) return {false, {}, {}, {}, {}, {}, {}};
    std::array<uint64_t, 3> ps = {p0, p1, p_ver};
    std::array<std::map<NBCKey, PolyModP>, 3> maps;
    std::array<bool, 3> oks = {false, false, false};

    #pragma omp parallel for schedule(static)
    for (int64_t pi = 0; pi < 3; ++pi) {
        oks[pi] = pass2_canonicalize_one_prime(
            r, M, normals_flat, const_nums, const_dens,
            num_exps_flat, num_nums, num_dens,
            nbc_exps_flat, nbc_nums, nbc_dens,
            ps[pi], maps[pi]
        );
    }
    if (!oks[0] || !oks[1] || !oks[2]) return {false, {}, {}, {}, {}, {}, {}};

    std::map<std::pair<NBCKey, Monom16>, std::array<uint64_t, 3>> merged;
    for (int pi = 0; pi < 3; ++pi) {
        for (const auto& [k, poly] : maps[pi]) {
            for (const auto& [m, c] : poly) {
                merged[{k, m}][pi] = c;
            }
        }
    }

    std::vector<NBCKey> out_keys;
    std::map<NBCKey, int64_t> key_to_id;
    std::vector<std::vector<int>> out_supps, out_pows;
    std::vector<uint8_t> out_monoms;
    std::vector<int64_t> out_key_ids, out_nums, out_dens;

    for (const auto& [km, vs] : merged) {
        int64_t num_v = 0, den_v = 1;
        if (!wang_1prime_verify(static_cast<int64_t>(vs[0]), static_cast<int64_t>(p0),
                                static_cast<int64_t>(vs[1]), static_cast<int64_t>(p1),
                                num_v, den_v)) {
            return {false, {}, {}, {}, {}, {}, {}};
        }
        int64_t dv_mod = den_v % static_cast<int64_t>(p_ver);
        if (dv_mod == 0) return {false, {}, {}, {}, {}, {}, {}};
        int64_t lhs = num_v % static_cast<int64_t>(p_ver);
        if (lhs < 0) lhs += static_cast<int64_t>(p_ver);
        int64_t rhs = static_cast<int64_t>(mulmod_61(vs[2], static_cast<uint64_t>(dv_mod), p_ver));
        if (lhs != rhs) return {false, {}, {}, {}, {}, {}, {}};
        if (num_v == 0) continue;

        auto it = key_to_id.find(km.first);
        int64_t kid;
        if (it == key_to_id.end()) {
            kid = static_cast<int64_t>(out_supps.size());
            key_to_id[km.first] = kid;
            out_supps.push_back(km.first.first);
            out_pows.push_back(km.first.second);
        } else {
            kid = it->second;
        }
        out_key_ids.push_back(kid);
        for (int j = 0; j < r; ++j) out_monoms.push_back(km.second.e[j]);
        out_nums.push_back(num_v);
        out_dens.push_back(den_v);
    }

    return {true, std::move(out_supps), std::move(out_pows), std::move(out_monoms),
            std::move(out_key_ids), std::move(out_nums), std::move(out_dens)};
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
    m.def("pass1_heap_peel_2prime_wang", &pass1_heap_peel_2prime_wang_cpp, "C++20 OpenMP 2-prime Pass 1 + Wang rational reconstruction");
    m.def("pass1_heap_peel_wide_modp", &pass1_heap_peel_wide_modp_cpp, "C++20 wide-key (M<=64) DAG Pass 1");
    m.def("pass1_heap_peel_wide_2prime_wang", &pass1_heap_peel_wide_2prime_wang_cpp, "C++20 OpenMP wide-key 2-prime Pass 1 + Wang reconstruction");
    m.def("pass1_heap_peel_multi_prime", &pass1_heap_peel_multi_prime_cpp, "OpenMP multi-prime Pass 1 peeling");
    m.def("peel_1d_linear_modp", &peel_1d_linear_modp_cpp, "C++20 1D linear NBC peeling + synthetic division");
    m.def("f2_bitpacked_solve", &f2_bitpacked_solve_cpp, "C++20 64-bit word-packed F_2 Gaussian elimination");
    m.def("verify_arithmetic_circuit_dag", &verify_arithmetic_circuit_dag_cpp, "C++20 multi-prime DAG gate-cone multiplier verifier");
    m.def("pass2_canonicalize_3prime_wang", &pass2_canonicalize_3prime_wang_cpp, "C++20 OpenMP 3-prime Pass 2 + canonicalization + Wang CRT");
}

