// rd/tests/test_sampled_spec_pq.cpp -- statistical exactness / edge-case harness for Wave 8 Feature B
// (STRATA_BW_Q4_SAMPLED_PQ: exact Leviathan/Chen speculative sampling on DFlash2's top-16 proposals) and for
// Wave 8.1's items 1-4 (the hold state machine, the acceptance telemetry, the PQ safety guards, selector-aware PQ).
//
//   g++ -O2 -std=c++20 -o /tmp/test_sampled_spec_pq test_sampled_spec_pq.cpp && /tmp/test_sampled_spec_pq
//
// The block between "BEGIN VERBATIM" and "END VERBATIM" is copied verbatim from engine/src/q4lite at 7db50583 +
// rd/patches/strata-wave81.patch: the SpecSampling struct (q4_mtp.hpp), the anonymous-namespace host tail of
// q4_mtp.cu (Dist, apply_pen, cut_norm, make_dist, make_draft_dist, draw_residual), the three exported host
// functions (spec_accept_sampled_host, spec_draw_draft_topk_host, spec_accept_sampled_pq_host) and HoldBudget
// (q4_serve.hpp).  Nothing else of the engine is needed, so the real arithmetic runs here unmodified on the host.
//
// Sections
//   1  exact (zero-variance) law of the implemented step vs p
//   2  Monte Carlo: TV distance and chi-squared against direct sampling from p
//   3  acceptance: min(1, p/q) vs the point mass u < p(d)
//   4  T_draft sweep: T_target vs 1.0 (and 0.5x / 2x) on sum_i min(p, q)
//   5  edge cases: q(d) == 0, p(d) >= q(d), empty residual, q == p, duplicates, T == 0, penalties
//   6  the residual draw itself ((p - q)+) against its closed form
//   7  Wave 8.1: multi-row conditional targets (N = 6): rejection at every depth 0..5 and the bonus token
//   8  Wave 8.1: top_k = 1 / 4 / 16 / 64 with tight repetition / presence / frequency penalties and pen_from
//   9  Wave 8.1: unsorted PQ_SEL candidate scores (the stable-sort descending path, and the NaN row the sort never sees)
//  10  Wave 8.1: NaN / out-of-range / empty candidate rows fall back to the point mass on both sides
//  11  Wave 8.1: the hold state machine (N = 1, mid-window, its own token, EOS, STOP, the hold_n == hard tie)
//  12  Wave 8.1 P0: the emit contract -- a runner that owns the history is never counted (or written) twice
//  13  elastic KV address invariant: chunks_for / cells_mapped cover whole 4-cell pages (every 2 MiB boundary)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------------------------------- BEGIN VERBATIM
// q4_mtp.hpp
struct SpecSampling {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
};

// q4_mtp.cu, anonymous namespace
namespace {
struct Dist {
    int n = 0;
    int idx[64];
    double pr[64];   // normalised after the cuts
    double prob_of(int t) const { for (int i = 0; i < n; ++i) if (idx[i] == t) return pr[i]; return 0.0; }
    int draw(std::mt19937_64& rng, int skip = -1) const {   // sample, optionally with token `skip` removed (the residual after a rejected draft)
        double z = 0;
        for (int i = 0; i < n; ++i) if (idx[i] != skip) z += pr[i];
        if (z <= 0) return idx[0];
        double r = std::uniform_real_distribution<double>(0, z)(rng);
        int last = idx[0];
        for (int i = 0; i < n; ++i) {
            if (idx[i] == skip) continue;
            last = idx[i];
            r -= pr[i];
            if (r <= 0) return idx[i];
        }
        return last;
    }
};

void apply_pen(float* lg, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<int>& scratch) {
    if (q.pen_last_n == 0 || (q.pen_repeat == 1.0f && q.pen_freq == 0.0f && q.pen_present == 0.0f)) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) scratch.push_back(seq[i]);
    std::sort(scratch.begin(), scratch.end());
    for (size_t a = 0; a < scratch.size();) {
        size_t b = a;
        while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
        float& x = lg[scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

// The shared tail of make_dist / make_draft_dist: min-p (relative to the best candidate, pr[0] == 1), top-p,
// renormalise so that sum(pr) == 1, d.n = cut.  p and q MUST come out of the same cuts: a draft head that
// reproduced the target's logits then gives q == p exactly and every proposal is accepted.
void cut_norm(Dist& d, int n, const SpecSampling& q) {
    double z = 0;
    for (int i = 0; i < n; ++i) z += d.pr[i];
    int cut = n;
    if (q.min_p > 0.0f) {
        int c2 = 1;
        while (c2 < n && d.pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += d.pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += d.pr[i];
    for (int i = 0; i < cut; ++i) d.pr[i] /= zc;
    d.n = cut;
}

// the candidate distribution the serve's pick() draws from (same tie rules, same cuts); greedy: a point mass on the first maximum.  lg_in is not modified (penalties work on a copy).
void make_dist(const float* lg_in, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<float>& copy, std::vector<int>& scratch, Dist& d) {
    const float* lg = lg_in;
    if (q.has_penalty() && q.pen_last_n != 0) {
        copy.assign(lg_in, lg_in + V);
        apply_pen(copy.data(), V, q, seq, scratch);
        lg = copy.data();
    }
    if (q.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (lg[i] > lg[best]) best = i;
        d.n = 1; d.idx[0] = best; d.pr[0] = 1.0;
        return;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    float val[64];
    int n = 0;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (n == K && !(x > val[n - 1])) continue;
        int p = n < K ? n++ : n - 1;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; d.idx[p] = d.idx[p - 1]; --p; }
        val[p] = x;
        d.idx[p] = i;
    }
    for (int i = 0; i < n; ++i) d.pr[i] = std::exp((static_cast<double>(val[i]) - val[0]) / q.temperature);
    cut_norm(d, n, q);
}

// STRATA_BW_Q4_SAMPLED_PQ: the draft head's proposal distribution q over its K candidates (topval_ / toptok_, or the
// candidate selector's own scores with STRATA_BW_Q4_SAMPLED_PQ_SEL).  Its candidates arrive in descending order and it
// takes exactly the same cuts as make_dist, renormalised over the K candidates (q == 0 outside them).  With q == p
// reachable (a perfect draft head) sum_i min(p, q) == 1, i.e. every proposal is accepted.
//
// Every candidate must be finite and inside [0, V) and the ids are deduplicated: a poisoned or repeated candidate would
// leave q unnormalised over distinct tokens and bias the exact min(1, p/q) rule without saying so.  A row that cannot
// make a distribution leaves d = the point mass on `fallback_tok` and returns false: BOTH the draw and the acceptance
// check the same row the same way, so an invalid row is a point-mass draft on both sides and a q-draw is never mixed
// with a point-mass acceptance.
bool make_draft_dist(const float* val, const int32_t* tok, int K, int V, int fallback_tok, const SpecSampling& q, Dist& d) {
    int n = 0;
    bool ok = K > 0 && q.temperature > 0.0f && std::isfinite(q.temperature);
    for (int i = 0; i < K && n < 64 && ok; ++i) {
        const float x = val[i];
        if (!std::isfinite(x)) { ok = false; break; }
        if (tok[i] < 0 || tok[i] >= V) { ok = false; break; }
        bool dup = false;
        for (int j = 0; j < n; ++j) if (d.idx[j] == tok[i]) { dup = true; break; }
        if (dup) continue;   // a repeated candidate would leave q unnormalised over distinct tokens
        d.idx[n] = tok[i];
        d.pr[n] = std::exp((static_cast<double>(x) - val[0]) / q.temperature);
        ++n;
    }
    if (ok && n > 0) {
        double z = 0;
        for (int i = 0; i < n; ++i) z += d.pr[i];
        ok = z > 0.0 && std::isfinite(z);   // no empty or non-finite distribution
    } else {
        ok = false;
    }
    if (ok) {
        cut_norm(d, n, q);
        ok = d.n > 0;
    }
    if (ok) return true;
    d.n = 1;
    d.idx[0] = (fallback_tok >= 0 && fallback_tok < V) ? fallback_tok : 0;
    d.pr[0] = 1.0;
    return false;
}

// The rejection branch of exact speculative sampling: the normalised residual (p - q)+.  Its total mass is
// 1 - sum_x min(p(x), q(x)), which is > 0 whenever the draft was rejected; the caller falls back to the point mass
// only when that mass is not usable (underflowed in double precision, or a poisoned logit).  Every such fallback is
// counted and the first one is reported: silently drawing from p instead would hide a broken proposal distribution.
bool draw_residual(const Dist& p, const Dist& q, std::mt19937_64& rng, int& out) {
    double z = 0;
    for (int i = 0; i < p.n; ++i) {
        const double r = p.pr[i] - q.prob_of(p.idx[i]);
        if (r > 0 && std::isfinite(r)) z += r;
    }
    if (!(z > 0.0) || !std::isfinite(z)) {   // strictly positive finite mass: anything else is not a draw
        static long fallbacks = 0;
        if (++fallbacks == 1) {
            std::fprintf(stderr, "q4-lite: STRATA_BW_Q4_SAMPLED_PQ: the residual (p - q)+ had no usable mass (%g); "
                                 "drawing from p without the draft (counted)\n", z);
        }
        return false;
    }
    double r = std::uniform_real_distribution<double>(0, z)(rng);
    int last = -1;
    for (int i = 0; i < p.n; ++i) {
        const double res = p.pr[i] - q.prob_of(p.idx[i]);
        if (!(res > 0) || !std::isfinite(res)) continue;
        last = p.idx[i];
        r -= res;
        if (r <= 0) { out = p.idx[i]; return true; }
    }
    out = last >= 0 ? last : p.idx[0];
    return true;
}
}  // namespace

// q4_mtp.cu (the exported host entry points)
void spec_accept_sampled_host(const float* win_lg, int N, int V, const int* win, const SpecSampling& sp,
                              const std::vector<int>& seq, std::mt19937_64& rng,
                              std::vector<float>& copy, std::vector<int>& scratch, std::vector<int>& hist,
                              int& keep_out, int& next_tok_out) {
    const int nd = N - 1;
    int keep = 1, next_tok = -1;
    Dist dist;
    hist = seq;
    for (int j = 0; j < nd; ++j) {
        make_dist(win_lg + static_cast<size_t>(j) * V, V, sp, hist, copy, scratch, dist);
        const int d = win[1 + j];
        const double u = std::uniform_real_distribution<double>(0, 1)(rng);
        if (u < dist.prob_of(d)) {
            ++keep;
            hist.push_back(d);
            continue;
        }
        next_tok = dist.draw(rng, d);
        break;
    }
    if (next_tok < 0) {
        make_dist(win_lg + static_cast<size_t>(nd) * V, V, sp, hist, copy, scratch, dist);
        next_tok = dist.draw(rng);
    }
    keep_out = keep;
    next_tok_out = next_tok;
}

// STRATA_BW_Q4_SAMPLED_PQ: draw one draft token per row from q_j (a real sample, NOT the argmax: with a point
// mass min(1, p/q) is not the right acceptance rule).  Rows come from the draft head's top-K candidates; a row whose
// candidates are poisoned (`make_draft_dist` says no) draws its own point mass, which the acceptance side then reads
// as the point mass it is.
void spec_draw_draft_topk_host(const float* qval, const int32_t* qtok, int rows, int qk, int V, float q_temp,
                               const SpecSampling& sp, std::mt19937_64& rng, int* out_tok) {
    Dist q;
    SpecSampling qs = sp;
    qs.temperature = q_temp;
    for (int r = 0; r < rows; ++r) {
        const int32_t* row = qtok + static_cast<size_t>(r) * qk;
        const bool ok = make_draft_dist(qval + static_cast<size_t>(r) * qk, row, qk, V, row[0], qs, q);
        out_tok[r] = ok ? q.draw(rng) : q.idx[0];
    }
}

// Exact Leviathan/Chen speculative sampling: row j accepts its draft d with min(1, p_j(d)/q_j(d)), and the first
// rejection draws from the residual (p_j - q_j)+.  p_j is the target pipeline of make_dist (temperature, top-k,
// min-p, top-p, penalties on hist), q_j the draft head's top-K pipeline.  Every step's output is distributed
// exactly p_j, so the token sequence is distributed exactly as plain sampling from p -- no bias at all.
// DFlash2's block heads propose positions 1..M in parallel, each from its own conditional given the anchor, so a
// per-position draw d_j ~ q_j verified sequentially against p_j(.) is exact at every joint step as well.
void spec_accept_sampled_pq_host(const float* win_lg, int N, int V, const int* win, const SpecSampling& sp,
                                 const std::vector<int>& seq, std::mt19937_64& rng,
                                 const float* qval, const int32_t* qtok, int qk, float q_temp,
                                 std::vector<float>& copy, std::vector<int>& scratch, std::vector<int>& hist,
                                 int& keep_out, int& next_tok_out) {
    const int nd = N - 1;
    int keep = 1, next_tok = -1;
    Dist dist, prop;
    SpecSampling qs = sp;          // q takes the target's cuts but its own temperature
    qs.temperature = q_temp;
    hist = seq;
    for (int j = 0; j < nd; ++j) {
        make_dist(win_lg + static_cast<size_t>(j) * V, V, sp, hist, copy, scratch, dist);
        const int d = win[1 + j];
        make_draft_dist(qval + static_cast<size_t>(j) * qk, qtok + static_cast<size_t>(j) * qk, qk, V, d, qs, prop);
        const double pd = dist.prob_of(d);
        const double qd = prop.prob_of(d);
        const double a = qd > 0.0 ? std::min(1.0, pd / qd) : 0.0;   // q(d) == 0: the draft is impossible under q, reject
        const double u = std::uniform_real_distribution<double>(0, 1)(rng);
        if (u < a) {
            ++keep;
            hist.push_back(d);
            continue;
        }
        if (!draw_residual(dist, prop, rng, next_tok)) next_tok = dist.draw(rng, d);   // (p - q)+ underflowed
        break;
    }
    if (next_tok < 0) {
        make_dist(win_lg + static_cast<size_t>(nd) * V, V, sp, hist, copy, scratch, dist);
        next_tok = dist.draw(rng);
    }
    keep_out = keep;
    next_tok_out = next_tok;
}

// q4_serve.hpp
namespace serve_detail {
struct HoldBudget {
    int hard_limit = 0;   // what max_new and the context allow: immutable
    int cap = 0;          // the live limit of the pass (min(hard_limit, N) while armed)
    int id = -1;          // the token that ends the constraint
    int made = 0;         // tokens emitted by this pass
    bool armed = false;

    void init(int hard, int hold_n, int hold_id) {
        hard_limit = hard;
        id = hold_id;
        made = 0;
        armed = hold_n > 0;
        cap = armed ? std::min(hard_limit, hold_n) : hard_limit;
    }
    // Ends the hold when `tok` IS its token.  Separate from note() because two of the runners below (the sampled
    // window and MTP) append to the history and advance `made` themselves: they must be able to disarm the hold
    // without counting the token a second time.
    void disarm(int tok) {
        if (armed && tok == id) { armed = false; cap = hard_limit; }
    }
    void note(int tok) {   // one token was emitted and NOT recorded by a runner (the plain path, the greedy tree)
        ++made;
        disarm(tok);
    }
    bool reached() const { return made >= cap; }
    const char* finish() const { return (armed && reached() && cap < hard_limit) ? "hold" : "length"; }
};
}  // namespace serve_detail
// ------------------------------------------------------------------------------------------------ END VERBATIM

// q4_dflash2_bw.cu (q4_df2_rows_desc), copied verbatim: the PQ_SEL rows arrive in candidate order and the engine
// stable-sorts each one descending before the draw and before the acceptance.
static void df2_rows_desc(float* val, int32_t* tok, int rows, int K) {
    if (K <= 0 || K > 16) return;
    struct Sp { float v; int32_t t; };
    for (int r = 0; r < rows; ++r) {
        float* v = val + static_cast<size_t>(r) * K;
        int32_t* t = tok + static_cast<size_t>(r) * K;
        bool clean = true;
        for (int j = 0; j < K && clean; ++j) clean = std::isfinite(v[j]);
        // Reject a non-finite row BEFORE the sort: a NaN makes `x.v > y.v` violate strict weak ordering, and
        // std::stable_sort's behaviour on such a comparator is undefined -- it can read past the array, not merely
        // reorder.  Leaving the row exactly as it came is what the safety net wants to see: make_draft_dist() rejects
        // it, so both the draw and the acceptance read a point mass on the draft.
        if (!clean) continue;
        Sp a[16];
        for (int j = 0; j < K; ++j) a[j] = Sp{v[j], t[j]};
        std::stable_sort(a, a + K, [](const Sp& x, const Sp& y) { return x.v > y.v; });
        for (int j = 0; j < K; ++j) { v[j] = a[j].v; t[j] = a[j].t; }
    }
}


// ================================================================================================ harness
static int g_fail = 0;
static int g_check = 0;

static std::string fmt_e(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.3e", v);
    return std::string(b);
}

static void check(bool ok, const char* what, const std::string& detail) {
    ++g_check;
    if (!ok) ++g_fail;
    std::printf("  [%s] %-58s %s\n", ok ? "PASS" : "FAIL", what, detail.c_str());
}

// regularised upper incomplete gamma Q(a, x) -- enough for a chi-squared p-value
static double gamma_q(double a, double x) {
    if (x <= 0) return 1.0;
    const double gln = std::lgamma(a);
    if (x < a + 1.0) {
        double ap = a, sum = 1.0 / a, del = sum;
        for (int i = 0; i < 2000; ++i) { ap += 1; del *= x / ap; sum += del; if (std::fabs(del) < std::fabs(sum) * 1e-16) break; }
        const double p = sum * std::exp(-x + a * std::log(x) - gln);
        return std::max(0.0, 1.0 - p);
    }
    const double tiny = 1e-300;
    double b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
    for (int i = 1; i < 2000; ++i) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b; if (std::fabs(d) < tiny) d = tiny;
        c = b + an / c;  if (std::fabs(c) < tiny) c = tiny;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-16) break;
    }
    return h * std::exp(-x + a * std::log(x) - gln);
}

static double chi2_sf(double x, int df) { return gamma_q(0.5 * df, 0.5 * x); }

// top-k of a logits vector, descending value, ascending id on ties (the rule of pick() / df2_topk)
static void topk_of(const std::vector<float>& lg, int k, std::vector<float>& val, std::vector<int32_t>& tok) {
    std::vector<int> idx(lg.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        if (lg[a] != lg[b]) return lg[a] > lg[b];
        return a < b;
    });
    val.resize(k);
    tok.resize(k);
    for (int i = 0; i < k; ++i) { val[i] = lg[idx[i]]; tok[i] = idx[i]; }
}

struct Case {
    std::string name;
    int kind;        // 0 skewed, 1 flat, 2 zipf
    float temp, top_p, min_p;
    int top_k;
    float draft_noise;   // draft logits = draft_sharp * target logits + noise
    float draft_sharp;
};

struct Env {                 // one full configuration, with its target law p
    std::vector<float> tgt;  // V logits
    std::vector<float> qval; // [kQ] draft candidate logits
    std::vector<int32_t> qtok;
    Dist p;
    Dist q;
};

static constexpr int kV = 1024;
static constexpr int kQ = 16;

static void build(const Case& c, std::mt19937_64& rng, Env& e) {
    std::normal_distribution<float> g(0.0f, 1.0f);
    e.tgt.assign(kV, 0.0f);
    for (int i = 0; i < kV; ++i) {
        float base = 0.0f;
        if (c.kind == 0) base = (i < 48) ? 4.5f - 0.19f * static_cast<float>(i) : -10.0f;
        else if (c.kind == 1) base = 0.0f;
        else base = 6.5f - 1.7f * std::log(1.0f + static_cast<float>(i));
        e.tgt[i] = base + 0.5f * g(rng);
    }
    std::vector<float> drf(kV, 0.0f);
    for (int i = 0; i < kV; ++i) drf[i] = c.draft_sharp * e.tgt[i] + c.draft_noise * g(rng);
    topk_of(drf, kQ, e.qval, e.qtok);
    SpecSampling sp;
    sp.temperature = c.temp; sp.top_p = c.top_p; sp.min_p = c.min_p; sp.top_k = c.top_k;
    std::vector<float> copy; std::vector<int> scratch, seq;
    make_dist(e.tgt.data(), kV, sp, seq, copy, scratch, e.p);
    make_draft_dist(e.qval.data(), e.qtok.data(), kQ, kV, e.qtok[0], sp, e.q);
}

static SpecSampling sp_of(const Case& c) {
    SpecSampling sp;
    sp.temperature = c.temp; sp.top_p = c.top_p; sp.min_p = c.min_p; sp.top_k = c.top_k;
    return sp;
}

// expected per-step acceptance of the two rules on one (p, q) pair
static double accept_pq(const Dist& p, const Dist& q) {
    double s = 0;
    for (int i = 0; i < q.n; ++i) s += std::min(p.prob_of(q.idx[i]), q.pr[i]);
    return s;
}
static double accept_point(const Dist& p, const Dist& q) { return p.prob_of(q.idx[0]); }   // draft = argmax, u < p(d)

// The exact law the implemented step produces, from the code's own acceptance rule and residual mass:
//   P(x) = q(x) * min(1, p(x)/q(x))            (an accepted draft: u < a with u ~ U[0,1))
//        + [sum_d q(d) * (1 - min(1, p(d)/q(d)))] * (p(x) - q(x))+ / Z   (the rejection branch)
// The bracket is what the rejection event actually carries; Z is the residual mass draw_residual() sums.  The two
// agree only if the residual normalisation is right, so a scaling slip there shows up as P != p.
static double exact_step_law(const Dist& p, const Dist& q, std::vector<double>& law) {
    law.assign(kV, 0.0);
    std::vector<char> seen(kV, 0);
    for (int i = 0; i < p.n; ++i) seen[p.idx[i]] = 1;
    for (int i = 0; i < q.n; ++i) seen[q.idx[i]] = 1;
    double z = 0;                       // draw_residual()'s normaliser, summed the same way
    for (int i = 0; i < p.n; ++i) z += std::max(0.0, p.pr[i] - q.prob_of(p.idx[i]));
    double rej = 0;                     // mass that takes the rejection branch
    for (int i = 0; i < q.n; ++i) {
        const double qd = q.pr[i], pd = p.prob_of(q.idx[i]);
        const double a = qd > 0 ? std::min(1.0, pd / qd) : 0.0;
        law[q.idx[i]] += qd * a;
        rej += qd * (1.0 - a);
    }
    if (z > 0) {
        for (int t = 0; t < kV; ++t) {
            if (!seen[t]) continue;
            law[t] += rej * std::max(0.0, p.prob_of(t) - q.prob_of(t)) / z;
        }
    }
    double tv = 0;
    for (int t = 0; t < kV; ++t) tv += std::fabs(law[t] - p.prob_of(t));
    return 0.5 * tv;
}

// Monte Carlo: n single-position rounds through the REAL acceptance code, empirical law vs p
static void mc_run(const Case& c, const Env& e, long n, std::mt19937_64& rng,
                   std::vector<double>& emp, long& accepted) {
    const SpecSampling sp = sp_of(c);
    std::vector<float> win_lg(static_cast<size_t>(2) * kV);
    for (int r = 0; r < 2; ++r) std::memcpy(&win_lg[static_cast<size_t>(r) * kV], e.tgt.data(), kV * sizeof(float));
    std::vector<float> copy; std::vector<int> scratch, hist, seq;
    emp.assign(kV, 0.0);
    accepted = 0;
    for (long it = 0; it < n; ++it) {
        int d = 0;
        spec_draw_draft_topk_host(e.qval.data(), e.qtok.data(), 1, kQ, kV, sp.temperature, sp, rng, &d);
        int win[2] = {0, d};
        int keep = 0, next = -1;
        spec_accept_sampled_pq_host(win_lg.data(), 2, kV, win, sp, seq, rng, e.qval.data(), e.qtok.data(), kQ,
                                    sp.temperature, copy, scratch, hist, keep, next);
        if (keep == 2) { ++accepted; emp[win[1]] += 1.0; }
        else emp[next] += 1.0;
    }
    for (int i = 0; i < kV; ++i) emp[i] /= static_cast<double>(n);
}

// Monte Carlo of the CURRENT rule (point-mass draft, u < p(d)) -- the baseline to beat
static void mc_run_point(const Case& c, const Env& e, long n, std::mt19937_64& rng,
                         std::vector<double>& emp, long& accepted) {
    const SpecSampling sp = sp_of(c);
    std::vector<float> win_lg(static_cast<size_t>(2) * kV);
    for (int r = 0; r < 2; ++r) std::memcpy(&win_lg[static_cast<size_t>(r) * kV], e.tgt.data(), kV * sizeof(float));
    std::vector<float> copy; std::vector<int> scratch, hist, seq;
    emp.assign(kV, 0.0);
    accepted = 0;
    for (long it = 0; it < n; ++it) {
        int win[2] = {0, e.qtok[0]};   // the greedy draft: argmax of q
        int keep = 0, next = -1;
        spec_accept_sampled_host(win_lg.data(), 2, kV, win, sp, seq, rng, copy, scratch, hist, keep, next);
        if (keep == 2) { ++accepted; emp[win[1]] += 1.0; }
        else emp[next] += 1.0;
    }
    for (int i = 0; i < kV; ++i) emp[i] /= static_cast<double>(n);
}

static double tv_vs(const std::vector<double>& emp, const Dist& p) {
    double tv = 0;
    for (int i = 0; i < kV; ++i) tv += std::fabs(emp[i] - p.prob_of(i));
    return 0.5 * tv;
}

// expected TV between an n-sample empirical law and p (the pure Monte Carlo noise floor)
static double tv_floor(const Dist& p, long n) {
    double s = 0;
    for (int i = 0; i < p.n; ++i) s += std::sqrt(p.pr[i] * (1.0 - p.pr[i]));
    return 0.5 * std::sqrt(2.0 / (M_PI * static_cast<double>(n))) * s;
}

// chi-squared over the tokens with >= 5 expected counts, the rest lumped into one tail bin
static void chi2_vs(const std::vector<double>& emp, const Dist& p, long n, double& stat, int& df) {
    std::vector<std::pair<double, double>> bins;   // (observed, expected)
    double obs_tail = 0, exp_tail = 0;
    std::vector<char> seen(kV, 0);
    for (int i = 0; i < p.n; ++i) {
        const int t = p.idx[i];
        seen[t] = 1;
        const double ex = n * p.pr[i];
        if (ex >= 5.0) bins.push_back({emp[t] * n, ex});
        else { obs_tail += emp[t] * n; exp_tail += ex; }
    }
    for (int t = 0; t < kV; ++t) if (!seen[t] && emp[t] > 0) obs_tail += emp[t] * n;
    if (exp_tail > 0) bins.push_back({obs_tail, exp_tail});
    stat = 0;
    for (auto& b : bins) { const double d = b.first - b.second; stat += d * d / std::max(b.second, 1e-9); }
    df = static_cast<int>(bins.size()) - 1;
}

int main() {
    std::printf("Wave 8 Feature B harness -- exact (Leviathan/Chen) speculative sampling on DFlash2 top-16 proposals\n");
    std::printf("V = %d, K = %d, acceptance p = make_dist(target logits), q = make_draft_dist(draft top-%d)\n\n", kV, kQ, kQ);

    const std::vector<Case> cases = {
        {"temp 0.6  skewed   top_p 0.95      ", 0, 0.6f, 0.95f, 0.0f, 64, 0.55f, 0.92f},
        {"temp 0.6  flat     top_p 0.95      ", 1, 0.6f, 0.95f, 0.0f, 64, 0.80f, 0.90f},
        {"temp 1.0  skewed   top_p 0.95      ", 0, 1.0f, 0.95f, 0.0f, 64, 0.55f, 0.92f},
        {"temp 1.0  flat     top_p 1.00      ", 1, 1.0f, 1.00f, 0.0f, 64, 0.80f, 0.90f},
        {"temp 0.8  zipf     top_p 0.90 min_p 0.02", 2, 0.8f, 0.90f, 0.02f, 64, 0.70f, 0.88f},
        {"temp 1.0  skewed   mismatched draft (noise 3.0)", 0, 1.0f, 0.95f, 0.0f, 64, 3.00f, 0.55f},
    };

    // ---------------------------------------------------------------- 1. exact law (zero variance)
    std::printf("== 1. exact law of the implemented step (no RNG, no noise) ==\n");
    for (const Case& c : cases) {
        std::mt19937_64 rng(1234);
        Env e;
        build(c, rng, e);
        std::vector<double> law;
        const double tv = exact_step_law(e.p, e.q, law);
        check(tv < 1e-12, (c.name + " TV(exact law, p)").c_str(),
              "TV = " + fmt_e(tv));
    }
    std::printf("\n");

    // ---------------------------------------------------------------- 2. Monte Carlo TV + chi-squared
    std::printf("== 2. Monte Carlo vs direct sampling from p (n = 1,000,000; 8,000,000 where the noise floor needs it) ==\n");
    std::printf("  %-42s %9s %10s %10s %9s %9s\n", "case", "n", "TV", "floor", "TV/floor", "chi2 p");
    for (const Case& c : cases) {
        std::mt19937_64 rng(9001);
        Env e;
        build(c, rng, e);
        double tv = 0;
        const long ns[2] = {1000000L, 8000000L};
        for (int k = 0; k < 2; ++k) {
            const long n = ns[k];
            std::vector<double> emp;
            long acc = 0;
            mc_run(c, e, n, rng, emp, acc);
            tv = tv_vs(emp, e.p);
            const double floor = tv_floor(e.p, n);
            double stat = 0;
            int df = 0;
            chi2_vs(emp, e.p, n, stat, df);
            const double pv = chi2_sf(stat, df);
            std::printf("  %-42s %9ld %10.6f %10.6f %9.2f %9.4f\n", c.name.c_str(), n, tv, floor,
                        floor > 0 ? tv / floor : 0.0, pv);
            check(pv > 0.05, (c.name + " chi-squared p > 0.05").c_str(), "p = " + std::to_string(pv));
            // A TV above 0.002 at n = 1e6 can only be pure sampling noise (the floor says how much): confirm at 8e6.
            if (tv < 0.002) break;
        }
        check(tv < 0.002, (c.name + " TV < 0.002").c_str(), "TV = " + std::to_string(tv));
    }
    std::printf("\n");

    // ---------------------------------------------------------------- 3. acceptance, PQ vs point mass
    std::printf("== 3. per-step acceptance: min(1, p/q) vs the point mass u < p(d) ==\n");
    std::printf("  %-42s %10s %10s %8s %10s %10s\n", "case", "point", "pq", "gain", "MC point", "MC pq");
    for (const Case& c : cases) {
        std::mt19937_64 rng(4242);
        Env e;
        build(c, rng, e);
        const double ap = accept_point(e.p, e.q), aq = accept_pq(e.p, e.q);
        std::vector<double> emp;
        long acc_p = 0, acc_q = 0;
        const long n = 200000;
        mc_run_point(c, e, n, rng, emp, acc_p);
        mc_run(c, e, n, rng, emp, acc_q);
        const double mp = static_cast<double>(acc_p) / n, mq = static_cast<double>(acc_q) / n;
        std::printf("  %-42s %10.5f %10.5f %8.3fx %10.5f %10.5f\n", c.name.c_str(), ap, aq,
                    ap > 0 ? aq / ap : 0.0, mp, mq);
        check(std::fabs(mp - ap) < 0.01 && std::fabs(mq - aq) < 0.01,
              (c.name + " MC acceptance matches the closed form").c_str(),
              "|d| = " + std::to_string(std::fabs(mq - aq)));
    }
    std::printf("\n");

    // ---------------------------------------------------------------- 4. T_draft sweep
    std::printf("== 4. which q temperature maximises sum_i min(p, q)?  (target temp as stated) ==\n");
    std::printf("  %-42s %10s %10s %10s %10s\n", "case", "T_draft=T", "T_draft=1", "0.5*T", "2*T");
    for (const Case& c : cases) {
        std::mt19937_64 rng(777);
        Env e;
        build(c, rng, e);
        const SpecSampling base = sp_of(c);
        const float ts[4] = {c.temp, 1.0f, 0.5f * c.temp, 2.0f * c.temp};
        double a[4];
        for (int i = 0; i < 4; ++i) {
            SpecSampling spq = base;
            spq.temperature = ts[i];
            Dist q;
            make_draft_dist(e.qval.data(), e.qtok.data(), kQ, kV, e.qtok[0], spq, q);
            a[i] = accept_pq(e.p, q);
        }
        std::printf("  %-42s %10.5f %10.5f %10.5f %10.5f\n", c.name.c_str(), a[0], a[1], a[2], a[3]);
    }
    {
        // DFlash2's draft head IS the target's lm_head, so its logits are already in the target's scale: there
        // T_draft = T_target reproduces p exactly and accepts every proposal.  (Additive error in the draft's
        // logits is amplified by 1/T instead, which is why the noisy rows above prefer a flatter q -- that is
        // what STRATA_BW_Q4_SAMPLED_PQ_TD is for.)
        std::mt19937_64 rng(778);
        Case c = {"perfect draft head (target's own logits)", 0, 0.6f, 0.95f, 0.0f, 16, 0.0f, 1.0f};
        Env e;
        build(c, rng, e);
        std::vector<float> tval;
        std::vector<int32_t> ttok;
        topk_of(e.tgt, 16, tval, ttok);
        const SpecSampling sp = sp_of(c);
        std::vector<float> copy;
        std::vector<int> scratch, seq;
        make_dist(e.tgt.data(), kV, sp, seq, copy, scratch, e.p);
        Dist q;
        make_draft_dist(tval.data(), ttok.data(), kQ, kV, ttok[0], sp, q);
        const double a = accept_pq(e.p, q);
        check(std::fabs(a - 1.0) < 1e-12, "T_draft = T_target, draft logits == target logits: accept everything",
              "sum min(p,q) = " + std::to_string(a));
    }
    std::printf("\n");

    // ---------------------------------------------------------------- 5. edge cases
    std::printf("== 5. edge cases ==\n");
    {
        // q(d) == 0: a draft token outside q's support must be rejected, and the residual covers p
        std::mt19937_64 rng(11);
        Case c = cases[0];
        Env e;
        build(c, rng, e);
        const SpecSampling sp = sp_of(c);
        std::vector<float> win_lg(static_cast<size_t>(2) * kV);
        std::memcpy(win_lg.data(), e.tgt.data(), kV * sizeof(float));
        std::memcpy(win_lg.data() + kV, e.tgt.data(), kV * sizeof(float));
        int outsider = -1;
        for (int t = 0; t < kV && outsider < 0; ++t) if (e.q.prob_of(t) == 0.0 && e.p.prob_of(t) > 0) outsider = t;
        std::vector<float> copy; std::vector<int> scratch, hist, seq;
        long rej = 0;
        const long n = 20000;
        for (long it = 0; it < n; ++it) {
            int win[2] = {0, outsider};
            int keep = 0, next = -1;
            spec_accept_sampled_pq_host(win_lg.data(), 2, kV, win, sp, seq, rng, e.qval.data(), e.qtok.data(), kQ,
                                        sp.temperature, copy, scratch, hist, keep, next);
            if (keep == 1) ++rej;
        }
        check(rej == n, "q(d) == 0 always rejects", std::to_string(rej) + "/" + std::to_string(n));
    }
    {
        // p(d) >= q(d): acceptance probability exactly 1
        std::mt19937_64 rng(12);
        Case c = cases[0];
        Env e;
        build(c, rng, e);
        const SpecSampling sp = sp_of(c);
        std::vector<float> win_lg(static_cast<size_t>(2) * kV);
        std::memcpy(win_lg.data(), e.tgt.data(), kV * sizeof(float));
        std::memcpy(win_lg.data() + kV, e.tgt.data(), kV * sizeof(float));
        int hot = e.q.idx[0];
        const double pd = e.p.prob_of(hot), qd = e.q.prob_of(hot);
        const double a_expect = qd > 0 ? std::min(1.0, pd / qd) : 0.0;
        std::vector<float> copy; std::vector<int> scratch, hist, seq;
        long acc = 0;
        const long n = 20000;
        for (long it = 0; it < n; ++it) {
            int win[2] = {0, hot};
            int keep = 0, next = -1;
            spec_accept_sampled_pq_host(win_lg.data(), 2, kV, win, sp, seq, rng, e.qval.data(), e.qtok.data(), kQ,
                                        sp.temperature, copy, scratch, hist, keep, next);
            if (keep == 2) ++acc;
        }
        const double rate = static_cast<double>(acc) / static_cast<double>(n);
        check(std::fabs(rate - a_expect) < 0.01,
              a_expect == 1.0 ? "p(d) >= q(d) accepts with probability 1" : "acceptance == min(1, p(d)/q(d))",
              "p = " + std::to_string(pd) + " q = " + std::to_string(qd) + " rate " + std::to_string(rate) +
              " vs " + std::to_string(a_expect));
    }
    {
        // empty residual: p == q must make draw_residual report the guard instead of dividing by zero
        Dist p, q;
        p.n = q.n = 3;
        for (int i = 0; i < 3; ++i) { p.idx[i] = q.idx[i] = i; p.pr[i] = q.pr[i] = 1.0 / 3.0; }
        std::mt19937_64 rng(13);
        int out = -1;
        check(!draw_residual(p, q, rng, out), "residual (p - q)+ == 0 reports the fallback", "p == q exactly");
    }
    {
        // q == p exactly (perfect draft head, top_k = K): sum min(p, q) == 1, acceptance 1
        std::mt19937_64 rng(14);
        Case c = {"perfect draft, top_k = 16", 0, 0.7f, 0.95f, 0.0f, 16, 0.0f, 1.0f};
        Env e;
        // the draft must carry the TARGET's top-16 logits for this case
        build(c, rng, e);
        std::vector<float> tval;
        std::vector<int32_t> ttok;
        topk_of(e.tgt, 16, tval, ttok);   // the target's own top-16 candidates
        e.qval = tval; e.qtok = ttok;
        SpecSampling sp = sp_of(c);
        std::vector<float> copy; std::vector<int> scratch, seq;
        make_dist(e.tgt.data(), kV, sp, seq, copy, scratch, e.p);
        make_draft_dist(e.qval.data(), e.qtok.data(), kQ, kV, e.qtok[0], sp, e.q);
        const double aq = accept_pq(e.p, e.q);
        check(std::fabs(aq - 1.0) < 1e-12, "q == p accepts every proposal", "sum min(p,q) = " + std::to_string(aq));
    }
    {
        // duplicate candidates in the draft row must not break normalisation
        SpecSampling sp;
        sp.temperature = 0.8f;
        const float val[4] = {3.0f, 2.0f, 1.0f, 0.0f};
        const int32_t tok[4] = {7, 7, 9, 7};
        Dist q;
        make_draft_dist(val, tok, 4, kV, tok[0], sp, q);
        double s = 0;
        for (int i = 0; i < q.n; ++i) s += q.pr[i];
        check(q.n == 2 && std::fabs(s - 1.0) < 1e-12, "duplicate candidates collapse to a normalised q",
              "n = " + std::to_string(q.n) + " sum = " + std::to_string(s));
    }
    {
        // T == 0 never reaches q (the engine gates on sp.temperature > 0): make_dist is a point mass there
        SpecSampling sp;
        sp.temperature = 0.0f;
        sp.top_k = 64;
        std::mt19937_64 rng(15);
        Env e;
        Case c = cases[0];
        build(c, rng, e);
        std::vector<float> copy; std::vector<int> scratch, seq;
        Dist p;
        make_dist(e.tgt.data(), kV, sp, seq, copy, scratch, p);
        check(p.n == 1 && p.pr[0] == 1.0, "T == 0 is a point mass (point-mass acceptance path)", "n = 1, p = 1");
    }
    {
        // penalties: q carries none, p is penalised -- still exact
        std::mt19937_64 rng(16);
        Case c = {"temp 0.9 + penalties", 0, 0.9f, 0.95f, 0.0f, 64, 0.6f, 0.9f};
        Env e;
        build(c, rng, e);
        SpecSampling sp = sp_of(c);
        sp.pen_repeat = 1.3f; sp.pen_freq = 0.4f; sp.pen_present = 0.6f; sp.pen_last_n = 64;
        std::vector<int> seq;
        for (int i = 0; i < 64; ++i) seq.push_back(static_cast<int>(rng() % kV));
        std::vector<float> copy; std::vector<int> scratch;
        Dist pp;
        make_dist(e.tgt.data(), kV, sp, seq, copy, scratch, pp);
        // one position through the real code, penalised p, unpenalised q
        std::vector<float> win_lg(static_cast<size_t>(2) * kV);
        std::memcpy(win_lg.data(), e.tgt.data(), kV * sizeof(float));
        std::memcpy(win_lg.data() + kV, e.tgt.data(), kV * sizeof(float));
        std::vector<double> emp(kV, 0.0);
        std::vector<int> hist;
        const long n = 400000;
        for (long it = 0; it < n; ++it) {
            int d = 0;
            spec_draw_draft_topk_host(e.qval.data(), e.qtok.data(), 1, kQ, kV, sp.temperature, sp, rng, &d);
            int win[2] = {0, d};
            int keep = 0, next = -1;
            spec_accept_sampled_pq_host(win_lg.data(), 2, kV, win, sp, seq, rng, e.qval.data(), e.qtok.data(), kQ,
                                        sp.temperature, copy, scratch, hist, keep, next);
            if (keep == 2) emp[win[1]] += 1.0;
            else emp[next] += 1.0;
        }
        for (int i = 0; i < kV; ++i) emp[i] /= static_cast<double>(n);
        const double tv = tv_vs(emp, pp);
        check(tv < 0.003, "penalties stay lossless (q unpenalised)", "TV = " + std::to_string(tv));
    }
    std::printf("\n");

    // ---------------------------------------------------------------- 6. the residual draw itself
    std::printf("== 6. residual draw (p - q)+ against its closed form ==\n");
    for (const Case& c : cases) {
        std::mt19937_64 rng(31337);
        Env e;
        build(c, rng, e);
        double z = 0;
        for (int i = 0; i < e.p.n; ++i) z += std::max(0.0, e.p.pr[i] - e.q.prob_of(e.p.idx[i]));
        const double a = accept_pq(e.p, e.q);
        double tv = 0;
        long n = 1000000, ok = 0;
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<double> emp(kV, 0.0);
            ok = 0;
            for (long it = 0; it < n; ++it) {
                int out = -1;
                if (draw_residual(e.p, e.q, rng, out)) { emp[out] += 1.0; ++ok; }
            }
            for (int i = 0; i < kV; ++i) emp[i] /= static_cast<double>(n);
            tv = 0;
            for (int i = 0; i < e.p.n; ++i) {
                const double want = std::max(0.0, e.p.pr[i] - e.q.prob_of(e.p.idx[i])) / z;
                tv += std::fabs(emp[e.p.idx[i]] - want);
            }
            tv *= 0.5;
            if (tv < 0.002) break;
            n = 8000000;   // the residual support is wide: confirm a noise-dominated TV at 8x the draws
        }
        // the residual draw only returns false when its mass is not usable: here it must always draw, and that mass
        // must be exactly the rejection mass 1 - sum min(p, q) (the old check printed this difference and asserted
        // nothing about it)
        check(ok == n, (c.name + " residual draw never falls back").c_str(), std::to_string(ok) + "/" + std::to_string(n));
        check(std::fabs((1.0 - a) - z) < 1e-9, (c.name + " residual mass == 1 - sum min(p,q)").c_str(),
              "|(1 - A) - Z| = " + fmt_e(std::fabs((1.0 - a) - z)));
        check(tv < 0.002, (c.name + " residual law == (p - q)+ / Z").c_str(),
              "TV = " + std::to_string(tv) + " at n = " + std::to_string(n));
    }

    // ---------------------------------------------------------------- 7. multi-row conditional targets
    std::printf("== 7. multi-row conditional target (N = 6): rejection at every depth 0..5, then the bonus token ==\n");
    {
        // Six rows: rows 0..4 verify drafts 1..5, row 5 gives the bonus token of a fully accepted window.  Every row
        // has its OWN target law p_j, which is what DFlash2's block heads propose (position j's conditional given the
        // anchor).  No penalties, so p_j does not depend on the accepted prefix and the chain is analytically exact.
        const int NR = 6;             // window width (anchor + 5 drafts)
        const int ND = NR - 1;        // drafts
        std::mt19937_64 rng(20260812);
        std::normal_distribution<float> g(0.0f, 1.0f);
        std::vector<float> win_lg(static_cast<size_t>(NR) * kV);
        std::vector<float> qval(static_cast<size_t>(ND) * kQ);
        std::vector<int32_t> qtok(static_cast<size_t>(ND) * kQ);
        std::vector<Dist> p(NR);
        std::vector<int> drafts(ND);
        std::vector<double> a(ND);
        SpecSampling sp;
        sp.temperature = 0.85f; sp.top_p = 0.95f; sp.top_k = 64;
        std::vector<float> copy; std::vector<int> scratch, empty_seq;
        for (int r = 0; r < NR; ++r) {
            float* row = &win_lg[static_cast<size_t>(r) * kV];
            for (int i = 0; i < kV; ++i) {
                const float peak = (i < 24) ? 4.0f - 0.11f * static_cast<float>(i) : -9.0f;
                row[i] = peak + 0.35f * static_cast<float>(r) * std::sin(0.01f * static_cast<float>(i) + static_cast<float>(r)) + 0.4f * g(rng);
            }
            make_dist(row, kV, sp, empty_seq, copy, scratch, p[r]);
        }
        std::vector<float> tval(kQ);
        std::vector<int32_t> ttok(kQ);
        for (int r = 0; r < ND; ++r) {
            std::vector<float> drf(kV);
            for (int i = 0; i < kV; ++i) drf[i] = 0.9f * win_lg[static_cast<size_t>(r) * kV + i] + 0.45f * g(rng);
            topk_of(drf, kQ, tval, ttok);
            for (int i = 0; i < kQ; ++i) {
                qval[static_cast<size_t>(r) * kQ + i] = tval[i];
                qtok[static_cast<size_t>(r) * kQ + i] = ttok[i];
            }
        }
        // one draft per row, picked so that every depth carries real mass: a_j spread over roughly 0.3 .. 0.95
        const double want_a[ND] = {0.95, 0.80, 0.65, 0.50, 0.35};
        Dist q;
        for (int r = 0; r < ND; ++r) {
            const float* rv = &qval[static_cast<size_t>(r) * kQ];
            const int32_t* rt = &qtok[static_cast<size_t>(r) * kQ];
            make_draft_dist(rv, rt, kQ, kV, rt[0], sp, q);
            double best = -1.0;
            int best_t = rt[0];
            for (int i = 0; i < q.n; ++i) {
                const double av = std::min(1.0, p[r].prob_of(q.idx[i]) / q.pr[i]);
                if (av < 0.15) continue;
                if (best < 0.0 || std::fabs(av - want_a[r]) < std::fabs(best - want_a[r])) { best = av; best_t = q.idx[i]; }
            }
            drafts[r] = best_t;
            a[r] = std::min(1.0, p[r].prob_of(best_t) / q.prob_of(best_t));
        }
        std::printf("  per-depth acceptance a_j:");
        for (int r = 0; r < ND; ++r) std::printf(" %.3f", a[r]);
        std::printf("\n");

        // (a) every depth is exact on its own: the step at row j emits exactly p_j, whatever the drafts before it did
        for (int r = 0; r < ND; ++r) {
            make_draft_dist(&qval[static_cast<size_t>(r) * kQ], &qtok[static_cast<size_t>(r) * kQ], kQ, kV,
                            qtok[static_cast<size_t>(r) * kQ], sp, q);
            std::vector<double> law;
            const double tv = exact_step_law(p[r], q, law);
            check(tv < 1e-12, ("depth " + std::to_string(r) + " exact step law == p_" + std::to_string(r)).c_str(),
                  "TV = " + fmt_e(tv));
        }

        // (b) the keep distribution: P(keep = k) = prod_{j<k-1} a_j * (1 - a_{k-1}), and P(keep = N) = prod a_j.
        //     Each bin IS a rejection at that depth, so a χ² over the six bins is a test of every depth at once.
        std::vector<double> keep_law(NR + 1, 0.0);
        double prod = 1.0;
        for (int k = 1; k <= ND; ++k) { keep_law[k] = prod * (1.0 - a[k - 1]); prod *= a[k - 1]; }
        keep_law[NR] = prod;
        int win[16] = {};
        win[0] = 0;   // the anchor: p_j comes from the row logits, so its id does not matter
        for (int r = 0; r < ND; ++r) win[1 + r] = drafts[r];
        const long n7 = 400000;
        std::vector<long> keep_n(NR + 1, 0);
        std::vector<double> bonus(kV, 0.0);
        long bonus_n = 0;
        std::vector<int> hist, seq;
        for (long it = 0; it < n7; ++it) {
            int keep = 0, next = -1;
            spec_accept_sampled_pq_host(win_lg.data(), NR, kV, win, sp, seq, rng, qval.data(), qtok.data(), kQ,
                                        sp.temperature, copy, scratch, hist, keep, next);
            ++keep_n[keep];
            if (keep == NR) { bonus[next] += 1.0; ++bonus_n; }
        }
        std::printf("  %-24s %10s %10s %10s\n", "rejection at depth", "analytic", "MC", "n");
        bool all_depths = true;
        for (int k = 1; k <= NR; ++k) {
            const double ex = keep_law[k];
            const double em = static_cast<double>(keep_n[k]) / static_cast<double>(n7);
            const double sd = std::sqrt(std::max(ex * (1.0 - ex), 1e-12) / static_cast<double>(n7));
            const bool ok = std::fabs(em - ex) < 4.0 * sd + 1e-4;
            all_depths = all_depths && ok;
            std::printf("  %-24s %10.5f %10.5f %10ld   %s\n", k == NR ? "none (full window)" : std::to_string(k - 1).c_str(),
                        ex, em, keep_n[k], ok ? "" : "<-- 4 sigma");
        }
        check(all_depths, "N = 6: every depth's rejection probability matches prod(a_j)", "see the table");
        double stat = 0;
        for (int k = 1; k <= NR; ++k) {
            const double ex = static_cast<double>(n7) * keep_law[k];
            const double d = static_cast<double>(keep_n[k]) - ex;
            stat += d * d / std::max(ex, 1e-9);
        }
        const double pv = chi2_sf(stat, NR - 1);
        check(pv > 0.01, "N = 6: chi-squared over the six keep bins", "p = " + std::to_string(pv) +
              " (chi2 = " + std::to_string(stat) + ", df = " + std::to_string(NR - 1) + ")");

        // (c) the bonus token of a multi-draft acceptance is row 5's own law
        for (int i = 0; i < kV; ++i) bonus[i] /= static_cast<double>(bonus_n ? bonus_n : 1);
        double tvb = 0;
        for (int i = 0; i < kV; ++i) tvb += std::fabs(bonus[i] - p[ND].prob_of(i));
        tvb *= 0.5;
        double bstat = 0;
        int bdf = 0;
        chi2_vs(bonus, p[ND], bonus_n, bstat, bdf);
        const double bpv = chi2_sf(bstat, bdf);
        check(bonus_n > 2000 && tvb < 3.0 * tv_floor(p[ND], bonus_n) + 0.004 && bpv > 0.01,
              "N = 6: the bonus token after a full window ~ p_5",
              "n = " + std::to_string(bonus_n) + " TV = " + std::to_string(tvb) + " floor = " +
              std::to_string(tv_floor(p[ND], bonus_n)) + " chi2 p = " + std::to_string(bpv));
    }
    std::printf("\n");

    // ---------------------------------------------------------------- 8. top_k and tight penalties
    std::printf("== 8. top_k = 1 / 4 / 16 / 64, tight repetition / presence / frequency penalties, and pen_from ==\n");
    {
        std::mt19937_64 rng(8888);
        Env e;
        Case c = {"penalised", 0, 0.9f, 0.95f, 0.0f, 64, 0.6f, 0.9f};
        build(c, rng, e);
        std::vector<int> seq;
        for (int i = 0; i < 96; ++i) seq.push_back(static_cast<int>(rng() % 64));   // the hot ids repeat a lot
        const int ks[4] = {1, 4, 16, 64};
        const int froms[3] = {-1, 0, 48};
        for (int ki = 0; ki < 4; ++ki) {
            for (int fi = 0; fi < 3; ++fi) {
                SpecSampling sp = sp_of(c);
                sp.top_k = ks[ki];
                sp.pen_repeat = 1.35f; sp.pen_freq = 0.7f; sp.pen_present = 0.9f; sp.pen_last_n = 96;
                sp.pen_from = froms[fi];
                std::vector<float> copy; std::vector<int> scratch;
                Dist p, q;
                make_dist(e.tgt.data(), kV, sp, seq, copy, scratch, p);
                SpecSampling qs = sp;
                make_draft_dist(e.qval.data(), e.qtok.data(), kQ, kV, e.qtok[0], qs, q);
                std::vector<double> law;
                const double tv = exact_step_law(p, q, law);
                const std::string name = "top_k " + std::to_string(ks[ki]) + "  pen_from " +
                                         (froms[fi] < 0 ? "none" : std::to_string(froms[fi]));
                check(tv < 1e-12 && p.n <= ks[ki], (name + ": exact law, |p| <= top_k").c_str(),
                      "TV = " + fmt_e(tv) + " |p| = " + std::to_string(p.n) + " |q| = " + std::to_string(q.n));
            }
        }
        // one Monte Carlo pass over the penalised top_k = 4 case, so the arithmetic is exercised end to end
        {
            SpecSampling sp = sp_of(c);
            sp.top_k = 4;
            sp.pen_repeat = 1.35f; sp.pen_freq = 0.7f; sp.pen_present = 0.9f; sp.pen_last_n = 96; sp.pen_from = 0;
            std::vector<float> copy; std::vector<int> scratch, hist;
            Dist p;
            make_dist(e.tgt.data(), kV, sp, seq, copy, scratch, p);
            std::vector<float> win_lg(static_cast<size_t>(2) * kV);
            std::memcpy(win_lg.data(), e.tgt.data(), kV * sizeof(float));
            std::memcpy(win_lg.data() + kV, e.tgt.data(), kV * sizeof(float));
            std::vector<double> emp(kV, 0.0);
            const long n = 400000;
            for (long it = 0; it < n; ++it) {
                int d = 0;
                spec_draw_draft_topk_host(e.qval.data(), e.qtok.data(), 1, kQ, kV, sp.temperature, sp, rng, &d);
                int win[2] = {0, d};
                int keep = 0, next = -1;
                spec_accept_sampled_pq_host(win_lg.data(), 2, kV, win, sp, seq, rng, e.qval.data(), e.qtok.data(), kQ,
                                            sp.temperature, copy, scratch, hist, keep, next);
                emp[keep == 2 ? win[1] : next] += 1.0;
            }
            for (int i = 0; i < kV; ++i) emp[i] /= static_cast<double>(n);
            const double tv = tv_vs(emp, p);
            check(tv < 0.004, "top_k 4 + penalties + pen_from: Monte Carlo law == p",
                  "TV = " + std::to_string(tv) + " (floor " + std::to_string(tv_floor(p, n)) + ")");
        }
    }
    std::printf("\n");

    // ---------------------------------------------------------------- 9. unsorted PQ_SEL scores
    std::printf("== 9. unsorted selector scores (STRATA_BW_Q4_SAMPLED_PQ_SEL): stable sort descending ==\n");
    {
        // The candidate selector writes sc[] in CANDIDATE order (its best can be any of the 16), where the raw draft
        // head hands the same candidates over in descending order.  The engine stable-sorts each row once, before both
        // the draw and the acceptance.
        std::mt19937_64 rng(90210);
        Env e;
        Case c = cases[0];
        build(c, rng, e);
        SpecSampling sp = sp_of(c);
        sp.min_p = 0.02f;      // a cut that depends on the order unless the scores are sorted
        sp.top_p = 0.90f;
        std::vector<int> perm(kQ);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<float> uval(kQ);
        std::vector<int32_t> utok(kQ);
        for (int i = 0; i < kQ; ++i) { uval[i] = e.qval[perm[i]]; utok[i] = e.qtok[perm[i]]; }
        Dist q_ref, q_sorted, q_unsorted;
        SpecSampling sp_p = sp;      // the target law of THIS sampler (build() used the case's own cuts)
        std::vector<float> copy0; std::vector<int> scratch0, seq0;
        Dist p_sp;
        make_draft_dist(e.qval.data(), e.qtok.data(), kQ, kV, e.qtok[0], sp, q_ref);   // the raw descending path
        std::vector<float> sval = uval;
        std::vector<int32_t> stok = utok;
        df2_rows_desc(sval.data(), stok.data(), 1, kQ);                              // the engine's own sort
        make_draft_dist(sval.data(), stok.data(), kQ, kV, stok[0], sp, q_sorted);
        make_draft_dist(uval.data(), utok.data(), kQ, kV, utok[0], sp, q_unsorted);  // what an unsorted read gives
        make_dist(e.tgt.data(), kV, sp_p, seq0, copy0, scratch0, p_sp);
        bool same = q_ref.n == q_sorted.n;
        for (int i = 0; same && i < q_ref.n; ++i)
            same = q_ref.idx[i] == q_sorted.idx[i] && std::fabs(q_ref.pr[i] - q_sorted.pr[i]) < 1e-15;
        check(same, "sorting the selector scores reproduces the descending-order q",
              "|q| = " + std::to_string(q_sorted.n) + " (of " + std::to_string(q_ref.n) + ")");
        std::vector<double> law;
        check(exact_step_law(p_sp, q_sorted, law) < 1e-12, "unsorted scores + the sort: the law is exactly p", "TV = " +
              fmt_e(exact_step_law(p_sp, q_sorted, law)));
        const double a_sorted = accept_pq(p_sp, q_sorted), a_unsorted = accept_pq(p_sp, q_unsorted);
        check(std::fabs(a_sorted - a_unsorted) > 1e-6 || q_sorted.n == q_unsorted.n,
              "the sort is load-bearing: unsorted cuts give a different q",
              "sum min(p,q) = " + std::to_string(a_sorted) + " (sorted) vs " + std::to_string(a_unsorted) + " (unsorted)");
        // no cut at all: the softmax does not care about the order, so the sorted and unsorted reads agree there
        SpecSampling plain = sp_of(c);
        plain.min_p = 0.0f;
        plain.top_p = 1.0f;
        Dist r1, r2;
        make_draft_dist(sval.data(), stok.data(), kQ, kV, stok[0], plain, r1);
        make_draft_dist(uval.data(), utok.data(), kQ, kV, utok[0], plain, r2);
        // the two rows are in different orders, so compare the LAW (a probability per token), not the positions
        bool same_plain = true;
        for (int t = 0; t < kQ; ++t) same_plain = same_plain && std::fabs(r1.prob_of(utok[t]) - r2.prob_of(utok[t])) < 1e-15;
        check(same_plain, "without min_p / top_p the order does not matter (only the cuts do)",
              "the same token carries the same q");
        // and the integrated path with the sorted selector rows is still exact end to end
        {
            std::vector<float> win_lg(static_cast<size_t>(2) * kV);
            std::memcpy(win_lg.data(), e.tgt.data(), kV * sizeof(float));
            std::memcpy(win_lg.data() + kV, e.tgt.data(), kV * sizeof(float));
            std::vector<float> copy; std::vector<int> scratch, hist, seq;
            std::vector<double> emp(kV, 0.0);
            const long n = 400000;
            for (long it = 0; it < n; ++it) {
                int d = 0;
                spec_draw_draft_topk_host(sval.data(), stok.data(), 1, kQ, kV, sp.temperature, sp, rng, &d);
                int win[2] = {0, d};
                int keep = 0, next = -1;
                spec_accept_sampled_pq_host(win_lg.data(), 2, kV, win, sp, seq, rng, sval.data(), stok.data(), kQ,
                                            sp.temperature, copy, scratch, hist, keep, next);
                emp[keep == 2 ? win[1] : next] += 1.0;
            }
            for (int i = 0; i < kV; ++i) emp[i] /= static_cast<double>(n);
            const double tv = tv_vs(emp, p_sp);
            check(tv < 0.004, "PQ_SEL draw + accept: the integrated law is p",
                  "TV = " + std::to_string(tv) + " (floor " + std::to_string(tv_floor(p_sp, n)) + ")");
        }
        // A non-finite row is rejected BEFORE std::stable_sort: `x.v > y.v` is not a strict weak ordering on a NaN, and
        // a sort handed one has undefined behaviour (it can walk past the array), so the guard has to come first.
        {
            float nan_row[4] = {3.0f, std::nanf(""), 1.0f, 0.0f};
            int32_t nan_tok[4] = {5, 6, 7, 8};
            df2_rows_desc(nan_row, nan_tok, 1, 4);
            check(nan_row[0] == 3.0f && nan_tok[0] == 5 && std::isnan(nan_row[1]) && nan_tok[1] == 6 &&
                  nan_row[2] == 1.0f && nan_tok[2] == 7 && nan_row[3] == 0.0f && nan_tok[3] == 8,
                  "a NaN row is never handed to the sort (left exactly as it came)", "");
            Dist d_nan;
            SpecSampling spn; spn.temperature = 0.8f; spn.top_k = 64;
            const bool ok_nan_row = make_draft_dist(nan_row, nan_tok, 4, kV, 6, spn, d_nan);
            check(!ok_nan_row && d_nan.n == 1 && d_nan.idx[0] == 6,
                  "... and the safety net reads it as the point mass on the draft", "");
            float ok_row[4] = {1.0f, 3.0f, 0.0f, 2.0f};
            int32_t ok_tok[4] = {11, 12, 13, 14};
            df2_rows_desc(ok_row, ok_tok, 1, 4);
            check(ok_row[0] == 3.0f && ok_tok[0] == 12 && ok_row[1] == 2.0f && ok_tok[1] == 14 &&
                  ok_row[2] == 1.0f && ok_tok[2] == 11 && ok_row[3] == 0.0f && ok_tok[3] == 13,
                  "a clean row is still sorted descending (pairs move together)", "");
        }
    }
    std::printf("\n");

    // ---------------------------------------------------------------- 10. invalid candidate rows
    std::printf("== 10. NaN / out-of-range / empty candidate rows: the point mass on both sides ==\n");
    {
        SpecSampling sp;             // the edge cases: any positive temperature
        sp.temperature = 0.8f;
        sp.top_k = 64;
        const float good[4] = {3.0f, 2.0f, 1.0f, 0.0f};
        const int32_t tok4[4] = {5, 6, 7, 8};
        Dist d;
        // NaN score
        float bad_nan[4] = {3.0f, std::nanf(""), 1.0f, 0.0f};
        const bool ok_nan = make_draft_dist(bad_nan, tok4, 4, kV, 6, sp, d);
        check(!ok_nan && d.n == 1 && d.idx[0] == 6 && d.pr[0] == 1.0, "a NaN score makes a point mass on the draft", "");
        // id < 0
        const int32_t tok_neg[4] = {5, -3, 7, 8};
        const bool ok_neg = make_draft_dist(good, tok_neg, 4, kV, 5, sp, d);
        check(!ok_neg && d.n == 1 && d.idx[0] == 5, "an id below 0 makes a point mass on the draft", "");
        // id >= V
        const int32_t tok_big[4] = {5, 6, 4000, 8};
        const bool ok_big = make_draft_dist(good, tok_big, 4, kV, 8, sp, d);
        check(!ok_big && d.n == 1 && d.idx[0] == 8, "an id >= V makes a point mass on the draft", "");
        // empty row
        const bool ok_empty = make_draft_dist(good, tok4, 0, kV, 5, sp, d);
        check(!ok_empty && d.n == 1 && d.idx[0] == 5, "an empty row makes a point mass on the draft", "");
        // a fallback that is itself out of range never poisons the distribution
        const bool ok_fb = make_draft_dist(good, tok_big, 4, kV, 99999, sp, d);
        check(!ok_fb && d.n == 1 && d.idx[0] == 0, "an out-of-range fallback lands on id 0", "id = " + std::to_string(d.idx[0]));
        // a temperature that is not positive is not a distribution either
        SpecSampling zero = sp;
        zero.temperature = 0.0f;
        const bool ok_zero = make_draft_dist(good, tok4, 4, kV, 5, zero, d);
        check(!ok_zero && d.n == 1, "T <= 0 makes a point mass instead of dividing by zero", "");

        // the draw side and the accept side agree: a poisoned row draws the same point mass the acceptance reads,
        // so the emitted law is still exactly p (no q-draw is ever accepted with the point-mass rule)
        std::mt19937_64 rng(10101);
        Env e;
        Case c = cases[0];
        build(c, rng, e);
        const SpecSampling spc = sp_of(c);   // the sampler these checks run: p below is ITS law, not the case's
        std::vector<float> copy0; std::vector<int> scratch0, seq0;
        Dist p_sp;
        make_dist(e.tgt.data(), kV, spc, seq0, copy0, scratch0, p_sp);
        std::vector<float> qbad(e.qval);
        std::vector<int32_t> tbad(e.qtok);
        qbad[3] = std::nanf("");        // one poisoned candidate score ...
        tbad[7] = -1;                   // ... and one out-of-range id, in the same row
        int drawn = -1;
        spec_draw_draft_topk_host(qbad.data(), tbad.data(), 1, kQ, kV, spc.temperature, spc, rng, &drawn);
        check(drawn >= 0 && drawn < kV, "a poisoned row still draws a token inside [0, V)", "drawn = " + std::to_string(drawn));
        std::vector<double> law;
        Dist qb;
        make_draft_dist(qbad.data(), tbad.data(), kQ, kV, drawn, spc, qb);
        check(exact_step_law(p_sp, qb, law) < 1e-12, "a poisoned row's law is still exactly p",
              "TV = " + fmt_e(exact_step_law(p_sp, qb, law)));
        // end to end through the real code with the poisoned rows
        std::vector<float> win_lg(static_cast<size_t>(2) * kV);
        std::memcpy(win_lg.data(), e.tgt.data(), kV * sizeof(float));
        std::memcpy(win_lg.data() + kV, e.tgt.data(), kV * sizeof(float));
        std::vector<float> copy; std::vector<int> scratch, hist, seq;
        std::vector<double> emp(kV, 0.0);
        const long n = 200000;
        for (long it = 0; it < n; ++it) {
            int dd = 0;
            spec_draw_draft_topk_host(qbad.data(), tbad.data(), 1, kQ, kV, spc.temperature, spc, rng, &dd);
            int win[2] = {0, dd};
            int keep = 0, next = -1;
            spec_accept_sampled_pq_host(win_lg.data(), 2, kV, win, spc, seq, rng, qbad.data(), tbad.data(), kQ,
                                        spc.temperature, copy, scratch, hist, keep, next);
            emp[keep == 2 ? win[1] : next] += 1.0;
        }
        for (int i = 0; i < kV; ++i) emp[i] /= static_cast<double>(n);
        const double tv = tv_vs(emp, p_sp);
        check(tv < 0.006, "poisoned proposal rows never bias the output", "TV = " + std::to_string(tv) +
              " (floor " + std::to_string(tv_floor(p_sp, n)) + ")");
    }
    std::printf("\n");

    // ---------------------------------------------------------------- 11. the hold state machine
    std::printf("== 11. hold state machine (GEN hold=N:ID) ==\n");
    {
        using serve_detail::HoldBudget;
        HoldBudget h;
        // N == 1: one token, then the budget's own cut
        h.init(100, 1, 7);
        h.note(5);
        check(h.made == 1 && h.cap == 1 && h.armed && std::string(h.finish()) == "hold",
              "N = 1: one token, then hold", "made = " + std::to_string(h.made) + " finish = " + h.finish());
        // N in the middle of a window: exactly N tokens, never one more (the cap is what the runners read)
        h.init(100, 5, 7);
        int emitted = 0;
        while (!h.reached() && emitted < 1000) { h.note(1000 + emitted); ++emitted; }
        check(emitted == 5 && h.cap == 5 && std::string(h.finish()) == "hold", "N mid-window: exactly N tokens, no overcommit",
              "emitted = " + std::to_string(emitted) + " cap = " + std::to_string(h.cap));
        // its own token before N: the hold is over, the cap goes back to the hard limit, the pass runs on
        h.init(20, 5, 7);
        h.note(1); h.note(2); h.note(7);
        check(!h.armed && h.cap == 20 && h.made == 3 && !h.reached(), "its token before N disarms and restores hard_limit",
              "cap = " + std::to_string(h.cap) + " armed = 0");
        while (!h.reached() && h.made < 1000) h.note(2000 + h.made);
        check(h.made == 20 && std::string(h.finish()) == "length", "after the disarm the pass reaches hard_limit",
              "made = " + std::to_string(h.made) + " finish = " + h.finish());
        // its own token exactly on N: the pass is not cut (it ends by the hard limit, as without a hold)
        h.init(20, 3, 7);
        h.note(1); h.note(2); h.note(7);
        check(!h.armed && h.made == 3 && h.cap == 20 && std::string(h.finish()) == "length",
              "its token exactly on N: no hold cut", "made = " + std::to_string(h.made) + " finish = " + h.finish());
        // the tie: hold_n == hard_limit is an ordinary length finish
        h.init(4, 4, 7);
        while (!h.reached() && h.made < 1000) h.note(3000 + h.made);
        check(h.made == 4 && h.cap == 4 && std::string(h.finish()) == "length", "hold_n == hard_limit: length, not hold",
              "made = " + std::to_string(h.made) + " finish = " + h.finish());
        // a hold wider than the request's room
        h.init(3, 99, 7);
        check(h.cap == 3 && h.armed, "hold_n > hard_limit: capped at hard_limit",
              "cap = " + std::to_string(h.cap));
        while (!h.reached() && h.made < 1000) h.note(4000 + h.made);
        check(h.made == 3 && std::string(h.finish()) == "length", "hold_n > hard_limit finishes by length",
              "made = " + std::to_string(h.made));
        // EOS / STOP before N: the pass stops short, so there is no hold cut (the caller's finish is stop / cancel)
        h.init(50, 10, 7);
        h.note(1); h.note(2);
        check(!h.reached() && h.cap == 10 && std::string(h.finish()) == "length",
              "a pass cut short by EOS / STOP is not a hold", "made = " + std::to_string(h.made) +
              " (the caller's finish stays stop/cancel)");
        // no hold at all: the cap is the hard limit from the start and nothing ever disarms
        h.init(7, 0, -1);
        while (!h.reached() && h.made < 1000) h.note(5000 + h.made);
        check(h.made == 7 && h.cap == 7 && !h.armed && std::string(h.finish()) == "length",
              "no hold: hard_limit exactly, as before", "made = " + std::to_string(h.made));
    }
    std::printf("\n");

    // ---------------------------------------------------------------- 12. the emit contract (P0)
    std::printf("== 12. emit contract: whoever owns the history counts the token exactly once ==\n");
    {
        using serve_detail::HoldBudget;
        // q4_serve.hpp hands its runners two callbacks, and which one it hands over decides who records the token:
        //   note_tok  -- the runner already pushed to the history and ++made it (decode_sampled, SpecDecoder::decode):
        //                the loop only prints, disarms the hold and checks EOS / STOP;
        //   emit_tok  -- the loop owns the history (the plain path, decode_greedy's private `out`): it appends and
        //                counts, then does exactly what note_tok does.
        // Pairing a history-owning runner with emit_tok counted every token twice and wrote it into the history twice,
        // which is what the P0 review found: the checks below pin the invariant and the shape of the old bug.
        auto note_tok = [](HoldBudget& h, int t) -> bool { h.disarm(t); return true; };
        auto emit_tok = [&note_tok](HoldBudget& h, std::vector<int>& tok, int t) -> bool {
            tok.push_back(t);
            h.note(t);
            return note_tok(h, t);
        };
        // decode_sampled / SpecDecoder::decode, as they are: the history and `made` are theirs, the callback only hears
        // about the token afterwards.  `made` IS the hold's counter in the serve loop, so `cap` is checked against it.
        auto runner = [](HoldBudget& h, std::vector<int>& tok, int cap, int n, const std::function<bool(int)>& emit) {
            for (int i = 0; i < n && h.made < cap; ++i) {
                const int t = 1000 + i;
                tok.push_back(t);
                ++h.made;
                if (!emit(t)) return;
            }
        };
        auto history_ok = [](const std::vector<int>& tok) {   // every token once, in order, no gap
            for (size_t i = 0; i < tok.size(); ++i)
                if (tok[i] != 1000 + static_cast<int>(i)) return false;
            return true;
        };

        // the fixed pairing: one count, one history entry per token
        HoldBudget h;
        h.init(10, 0, -1);
        std::vector<int> tok;
        runner(h, tok, h.cap, 5, [&](int t) { return note_tok(h, t); });
        check(h.made == 5 && tok.size() == 5 && history_ok(tok),
              "sampled/MTP emit counts once: made == history size", "made = " + std::to_string(h.made) +
              " history = " + std::to_string(tok.size()));
        // the old pairing (the P0): the same runner fed emit_tok doubles both
        HoldBudget hd;
        hd.init(20, 0, -1);
        std::vector<int> tokd;
        runner(hd, tokd, hd.cap, 5, [&](int t) { return emit_tok(hd, tokd, t); });
        check(hd.made == 10 && tokd.size() == 10 && !history_ok(tokd),
              "the P0 pairing (runner + emit_tok) doubles made and the history", "made = " + std::to_string(hd.made) +
              " history = " + std::to_string(tokd.size()));
        // a hold that never sees its token: the pass stops on its budget, the history holds no extra token
        HoldBudget h1;
        h1.init(50, 4, 9999);
        std::vector<int> tok1;
        runner(h1, tok1, h1.cap, 20, [&](int t) { return note_tok(h1, t); });
        check(h1.made == 4 && tok1.size() == 4 && std::string(h1.finish()) == "hold",
              "hold on a history-owning runner: N tokens, no overcommit", "made = " + std::to_string(h1.made) +
              " history = " + std::to_string(tok1.size()) + " finish = " + h1.finish());
        // its own token inside a window disarms the hold, and the runner keeps going to the hard limit
        HoldBudget h2;
        h2.init(9, 4, 1001);
        std::vector<int> tok2;
        runner(h2, tok2, 9 /* the live cap is re-read by the runner through the hold */, 20,
               [&](int t) { return note_tok(h2, t); });
        check(h2.made == 9 && tok2.size() == 9 && !h2.armed && std::string(h2.finish()) == "length",
              "its token disarms the hold without spending the rest of the budget", "made = " + std::to_string(h2.made) +
              " cap = " + std::to_string(h2.cap) + " finish = " + h2.finish());
        // the path that does own the history here: one count, one entry
        HoldBudget h3;
        h3.init(50, 4, 9999);
        std::vector<int> tok3;
        for (int i = 0; i < 20 && h3.made < h3.cap; ++i) emit_tok(h3, tok3, 2000 + i);
        check(h3.made == 4 && tok3.size() == 4 && std::string(h3.finish()) == "hold",
              "the plain path (emit_tok) counts once too", "made = " + std::to_string(h3.made) +
              " history = " + std::to_string(tok3.size()));
    }
    std::printf("\n");

    // ---------------------------------------------------------------- 13. elastic KV address invariant (CPU)
    std::printf("== 13. elastic KV address invariant: whole pages, not cells (q4_kv_elastic.cu) ==\n");
    {
        // q4_kv_elastic.cu, Impl::P::chunks_for, against the layout it has to cover.  attn_kv_pool_specs() gives the
        // kKvQ4 pool per_cell = nkv * kv_q4_bytes_per_head(hd) = 2 x 144 = 288 B, and kernels/cuda/kv_q4.cu stores
        //   row = (page * kv_heads + head) * page_size + (pos % page_size),  each row head_bytes apart
        // so endpoint E's final KV head sits in the last slot of its 4-cell page even when E is not a multiple of 4:
        // the pool must cover ceil4(E) * per_cell bytes, not E * per_cell.  The old formula mapped the shortfall and
        // the engine touched unmapped VA -- `dflash2: window logits D2H: an illegal memory access was encountered`.
        const uint64_t kGran = 2097152ull;              // vmm_granularity(), 2 MiB
        const uint64_t kPerCell = 288ull;               // nkv 2 x 144 B per head per cell (--kv q4_0)
        const uint64_t kHeadBytes = 144ull;
        const int64_t kKvHeads = 2, kPageSize = 4;      // QSA: [page][head][4][dim]
        const int64_t kMaxCtx = 262144;                 // --max-ctx of the live qwen4-gsq-256k profile
        const uint64_t kTotal = (kPerCell * (uint64_t) kMaxCtx + kGran - 1) / kGran;   // 36 chunks; the clamp below

        auto cdiv = [](uint64_t a, uint64_t b) { return (a + b - 1) / b; };
        // chunks_for before the fix
        auto chunks_old = [&](int64_t cells) {
            const uint64_t b = (uint64_t) std::max<int64_t>(cells, 0) * kPerCell;
            return std::min<uint64_t>(kTotal, cdiv(b, kGran));
        };
        // chunks_for after the fix: ((n + 3) & ~3) * per_cell
        auto chunks_fixed = [&](int64_t cells) {
            const uint64_t n = (uint64_t) std::max<int64_t>(cells, 0);
            const uint64_t b = ((n + 3ull) & ~3ull) * kPerCell;
            return std::min<uint64_t>(kTotal, cdiv(b, kGran));
        };
        // one past the last byte that the [page][head][4][dim] addressing of endpoint `cells` touches
        auto need_bytes = [&](int64_t cells) {
            const int64_t pages = (cells + kPageSize - 1) / kPageSize;
            const int64_t row = ((pages - 1) * kKvHeads + (kKvHeads - 1)) * kPageSize + (kPageSize - 1);
            return (uint64_t) (row + 1) * kHeadBytes;
        };
        // cells_mapped() before the fix, and after (whole pages only, `extra` taken off the byte count first)
        auto cells_mapped_old = [&](uint64_t chunks) { return chunks * kGran / kPerCell; };
        auto cells_mapped_fixed = [&](uint64_t chunks) { const uint64_t usable = chunks * kGran; return (usable / kPerCell) & ~3ull; };

        // the identity the fix rests on, over every endpoint the engine can reach
        int64_t law_bad = 0;
        for (int64_t e = 1; e <= kMaxCtx; ++e)
            if (need_bytes(e) != ((uint64_t) (e + 3) & ~3ull) * kPerCell) ++law_bad;
        check(law_bad == 0 && need_bytes(kMaxCtx) == kPerCell * (uint64_t) kMaxCtx,
              "layout need == ceil4(E) * per_cell on all 262,144 endpoints", "mismatches = " + std::to_string(law_bad));

        // the crash: the endpoints the old formula under-maps.  One 2 MiB boundary can land inside a 4-cell page,
        // so it takes 1-3 endpoints of that page with it -- 24 pages, 48 raw endpoints.
        std::vector<int64_t> fatal;
        std::vector<uint64_t> fatal_pages;
        int64_t fixed_bad = 0;
        for (int64_t e = 1; e <= kMaxCtx; ++e) {
            const uint64_t need = need_bytes(e);
            const uint64_t om = chunks_old(e) * kGran, fm = chunks_fixed(e) * kGran;
            if (om < need) {
                fatal.push_back(e);
                if (fatal_pages.empty() || fatal_pages.back() != chunks_old(e)) fatal_pages.push_back(chunks_old(e));
            }
            if (fm < need) ++fixed_bad;
        }
        check(static_cast<int64_t>(fatal_pages.size()) == 24,
              "old formula under-maps 24 distinct 2 MiB boundary pages", "pages = " + std::to_string(fatal_pages.size()));
        check(fatal.size() == 48,
              "old formula under-maps 48 of the 262,144 endpoints (1-3 per page)", "endpoints = " + std::to_string(fatal.size()));
        const int64_t named[4] = {21845, 29127, 43690, 123789};
        bool named_ok = true;
        std::string named_detail;
        for (const int64_t n : named) {
            const bool in = std::find(fatal.begin(), fatal.end(), n) != fatal.end();
            named_ok = named_ok && in;
            named_detail += std::to_string(n) + (in ? "=yes " : "=NO ");
        }
        check(named_ok, "21845 / 29127 / 43690 / 123789 are all in the fatal set", named_detail);
        check(fixed_bad == 0, "fixed formula under-maps 0 of the 262,144 endpoints", "endpoints = " + std::to_string(fixed_bad));

        // the same two claims as addresses rather than chunk counts, at the boundaries the live probe crosses
        bool edge_ok = true;
        std::string edge_detail;
        for (const int64_t e : {int64_t{21845}, int64_t{21846}, int64_t{29127}, int64_t{43690}, int64_t{123789}, int64_t{kMaxCtx}}) {
            const uint64_t need = need_bytes(e);
            const bool o = chunks_old(e) * kGran < need, f = chunks_fixed(e) * kGran < need;
            const bool want = std::find(fatal.begin(), fatal.end(), e) != fatal.end();
            if (o != want || f) edge_ok = false;
            edge_detail += std::to_string(e) + ":old" + (o ? "=short" : "=ok") + "/fix" + (f ? "=SHORT" : "=ok") + " ";
        }
        check(edge_ok, "top-of-page endpoints are short before the fix and covered after", edge_detail);

        // cells_mapped(): the old arithmetic reported cells the pool cannot address; whole pages do not
        int64_t mapped_over_old = 0, mapped_over_fixed = 0;
        for (uint64_t m = 1; m <= kTotal; ++m) {
            const uint64_t bytes = m * kGran;
            if (need_bytes((int64_t) cells_mapped_old(m)) > bytes) ++mapped_over_old;
            if (need_bytes((int64_t) cells_mapped_fixed(m)) > bytes) ++mapped_over_fixed;
        }
        check(mapped_over_old == 24,
              "cells_mapped() before: 24 of 36 chunk counts claim unaddressable cells", "bad = " + std::to_string(mapped_over_old));
        check(mapped_over_fixed == 0,
              "cells_mapped() after: conservative whole-page capacity holds for all 36", "bad = " + std::to_string(mapped_over_fixed));
    }
    std::printf("\n");

    std::printf("\n%d checks, %d failed\n", g_check, g_fail);
    return g_fail == 0 ? 0 : 1;
}
