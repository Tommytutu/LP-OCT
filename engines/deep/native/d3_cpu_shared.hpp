// Parallel exact D3 reduction with deterministic thread-local minima. Every unordered feature triple is counted
// once; its eight class histograms serve all six root/child feature orders.
#include <array>
#include <cstddef>

struct D3ClassWords {
    int count = 0, words = 0;
    std::vector<U> zero;
    std::vector<int> single, pair;
};

static U d3_extract(U x, U mask, bool bmi2) {
    if (bmi2)
        return _pext_u64(x, mask);
    U result = 0, bit = 1;
    while (mask) {
        U low = mask & (~mask + 1);
        if (x & low)
            result |= bit;
        mask ^= low;
        bit <<= 1;
    }
    return result;
}

static void d3_shared_counts(const U *zero, const U *labels, bool binary, const double *costs,
                             const unsigned char *allowed, const double *floors,
                             const unsigned char *dominated, const int *ip, double weight, double *output,
                             int *tail, unsigned char *reasons, int threads = 1) {
    const int F = ip[0], W = ip[1], n = ip[2], early = ip[4], ml = ip[5], bounds = ip[6];
    const int K = binary ? 2 : ip[10];
    const double INF = 1e300;
    const U last = n % 64 ? (U(1) << (n % 64)) - 1 : ~U(0);
    int cpu[4];
    __cpuidex(cpu, 7, 0);
    const bool bmi2 = (cpu[1] & (1 << 8)) != 0;
    std::vector<D3ClassWords> classes(K);
    std::vector<U> mask(W);
    for (int c = 0; c < K; ++c) {
        auto &d = classes[c];
        for (int w = 0; w < W; ++w) {
            const U valid = w == W - 1 ? last : ~U(0);
            mask[w] = (binary ? (c ? labels[w] : ~labels[w]) : labels[size_t(c) * W + w]) & valid;
            d.count += pop(mask[w]);
        }
        d.words = (d.count + 63) / 64;
        d.zero.assign(size_t(F) * d.words, 0);
        d.single.assign(F, 0);
        d.pair.assign(size_t(F) * F, 0);
// Compact each class separately: the total word count is about n/64,
// instead of scanning the whole row set once for every class.
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int f = 0; f < F; ++f) {
            int position = 0;
            for (int w = 0; w < W; ++w) {
                const int bits = pop(mask[w]);
                if (!bits)
                    continue;
                const U value = d3_extract(zero[size_t(f) * W + w], mask[w], bmi2);
                const int dest = position / 64, offset = position % 64;
                d.zero[size_t(f) * d.words + dest] |= value << offset;
                if (offset && offset + bits > 64)
                    d.zero[size_t(f) * d.words + dest + 1] |= value >> (64 - offset);
                position += bits;
            }
            int count = 0;
            for (int w = 0; w < d.words; ++w)
                count += pop(d.zero[size_t(f) * d.words + w]);
            d.single[f] = count;
            d.pair[size_t(f) * F + f] = count;
        }
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int f = 0; f < F; ++f)
            for (int g = f + 1; g < F; ++g) {
                int count = 0;
                for (int w = 0; w < d.words; ++w)
                    count += pop(d.zero[size_t(f) * d.words + w] & d.zero[size_t(g) * d.words + w]);
                d.pair[size_t(f) * F + g] = d.pair[size_t(g) * F + f] = count;
            }
    }
    const size_t slots = size_t(4) * F * F;
    std::fill(output, output + slots, INF);
    std::fill(tail, tail + slots, -2);
    std::fill(reasons, reasons + slots, 0);
    for (int f = 0; f < F; ++f)
        for (int g = 0; g < F; ++g)
            for (int q = 0; q < 4; ++q) {
                const int a = q / 2, b = q % 2;
                const size_t out = (size_t(q) * F + f) * F + g;
                if (f == g || !allowed[f] || !allowed[(1 + a) * F + g])
                    continue;
                if (dominated[a * F + f]) {
                    reasons[out] = 2;
                    continue;
                }
                int total = 0, majority = 0;
                for (const auto &d : classes) {
                    const int fg = d.pair[size_t(f) * F + g];
                    const int v = !a ? (!b ? fg : d.single[f] - fg)
                                     : (!b ? d.single[g] - fg : d.count - d.single[f] - d.single[g] + fg);
                    total += v;
                    majority = std::max(majority, v);
                }
                if (total < ml)
                    continue;
                output[out] = early ? weight * (total - majority) : INF;
                tail[out] = early ? -1 : -2;
                reasons[out] = (bounds && early && output[out] <= floors[3 + q]) ? 3 : 1;
            }
    std::vector<double> local_values;
    std::vector<int> local_tails;
    if (threads > 1) {
        local_values.resize(slots * threads);
        local_tails.resize(slots * threads);
        for (int t = 0; t < threads; ++t) {
            std::copy(output, output + slots, local_values.data() + slots * t);
            std::copy(tail, tail + slots, local_tails.data() + slots * t);
        }
    }
    auto update = [&](int f, int g, int h, int a, int b, int errors, int n0, int n1) {
        const int q = 2 * a + b;
        const size_t out = (size_t(q) * F + f) * F + g;
        if (reasons[out] != 1 || !allowed[(3 + q) * F + h] || n0 < ml || n1 < ml)
            return;
        double *values = threads == 1 ? output : local_values.data() + slots * omp_get_thread_num();
        int *actions = threads == 1 ? tail : local_tails.data() + slots * omp_get_thread_num();
        const double value = costs[(3 + q) * F + h] + weight * errors;
        if (value < values[out] || (value == values[out] && actions[out] >= 0 && h < actions[out])) {
            values[out] = value;
            actions[out] = h;
        }
        // Keep the reason value as "searched" for diagnostics; a tight lower
        // bound can still skip subsequent candidates without changing the value.
    };
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int i = 0; i < F; ++i)
        for (int j = i + 1; j < F; ++j)
            for (int k = j + 1; k < F; ++k) {
                std::array<int, 8> total{}, majority{};
                for (const auto &d : classes) {
                    if (!d.count)
                        continue;
                    const int si = d.single[i], sj = d.single[j], sk = d.single[k];
                    const int ij = d.pair[size_t(i) * F + j], ik = d.pair[size_t(i) * F + k],
                              jk = d.pair[size_t(j) * F + k];
                    int triple = 0;
                    // A missing cell in any pair table determines the three-way
                    // intersection exactly (containment, disjointness, or full union).
                    if (!ij || !ik || !jk)
                        triple = 0;
                    else if (ij == si)
                        triple = ik;
                    else if (ij == sj)
                        triple = jk;
                    else if (ij == si + sj - d.count)
                        triple = ik + jk - sk;
                    else if (ik == si)
                        triple = ij;
                    else if (ik == sk)
                        triple = jk;
                    else if (ik == si + sk - d.count)
                        triple = ij + jk - sj;
                    else if (jk == sj)
                        triple = ij;
                    else if (jk == sk)
                        triple = ik;
                    else if (jk == sj + sk - d.count)
                        triple = ij + ik - si;
                    else {
                        const U *a = d.zero.data() + size_t(i) * d.words;
                        const U *b = d.zero.data() + size_t(j) * d.words;
                        const U *c = d.zero.data() + size_t(k) * d.words;
                        int s0 = 0, s1 = 0, s2 = 0, s3 = 0, w = 0;
                        for (; w + 3 < d.words; w += 4) {
                            s0 += pop(a[w] & b[w] & c[w]);
                            s1 += pop(a[w + 1] & b[w + 1] & c[w + 1]);
                            s2 += pop(a[w + 2] & b[w + 2] & c[w + 2]);
                            s3 += pop(a[w + 3] & b[w + 3] & c[w + 3]);
                        }
                        triple = s0 + s1 + s2 + s3;
                        for (; w < d.words; ++w)
                            triple += pop(a[w] & b[w] & c[w]);
                    }
                    const int v[8] = {triple,
                                      ij - triple,
                                      ik - triple,
                                      si - ij - ik + triple,
                                      jk - triple,
                                      sj - ij - jk + triple,
                                      sk - ik - jk + triple,
                                      d.count - si - sj - sk + ij + ik + jk - triple};
                    for (int t = 0; t < 8; ++t) {
                        total[t] += v[t];
                        majority[t] = std::max(majority[t], v[t]);
                    }
                }
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b) {
                        int t = 4 * a + 2 * b, u = t + 1, e = total[t] + total[u] - majority[t] - majority[u];
                        update(i, j, k, a, b, e, total[t], total[u]);
                        update(j, i, k, b, a, e, total[t], total[u]);
                        t = 4 * a + b;
                        u = t + 2;
                        e = total[t] + total[u] - majority[t] - majority[u];
                        update(i, k, j, a, b, e, total[t], total[u]);
                        update(k, i, j, b, a, e, total[t], total[u]);
                        t = 2 * a + b;
                        u = t + 4;
                        e = total[t] + total[u] - majority[t] - majority[u];
                        update(j, k, i, a, b, e, total[t], total[u]);
                        update(k, j, i, b, a, e, total[t], total[u]);
                    }
            }
    if (threads > 1) {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int o = 0; o < int(slots); ++o) {
            for (int t = 0; t < threads; ++t) {
                const size_t ix = slots * t + o;
                const double v = local_values[ix];
                const int a = local_tails[ix];
                if (v < output[o] || (v == output[o] && tail[o] >= 0 && a < tail[o])) {
                    output[o] = v;
                    tail[o] = a;
                }
            }
        }
    }
    for (int q = 0; q < 4; ++q)
        for (int f = 0; f < F; ++f)
            for (int g = 0; g < F; ++g) {
                const size_t out = (size_t(q) * F + f) * F + g;
                if (reasons[out] == 1 || reasons[out] == 3)
                    output[out] += .25 * costs[f] + .5 * costs[(1 + q / 2) * F + g];
            }
}
