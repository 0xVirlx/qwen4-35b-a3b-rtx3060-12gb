// engine/tests/q4lite/test_vision_ondemand.cpp - the state machine behind q4lite --vision-ondemand, without a card.
//
//   g++ -O2 -std=c++20 -I engine/include -I engine/src/ling32 engine/tests/q4lite/test_vision_ondemand.cpp -o test_vision_ondemand
//
// What is under test is the part that must be provably leak-free -- core::VmmLease, the borrow/map/release machine that lends
// the picture encoder the elastic tier's 2 MiB chunks -- plus the byte arithmetic the lease's sizes come from
// (ling32::vision_gpu_weights_bytes / vision_gpu_scratch_bytes).  The CUDA half of ling32_vision_gpu.cu is not linked: a
// fake range and a fake chunk source stand in for the driver and for q4lite::ChunkPool, with the same contract.
//
//   (a) the exact byte and chunk arithmetic: the weights count the float32 norms and biases (and patch_embed's kernel) as
//       f32, not as 2-byte tensors, every tensor 256-byte aligned;
//   (b) borrow n chunks, release them: the source has every handle back, nothing stays mapped, the VA is reusable;
//   (c) a source that hands over fewer chunks than asked, and a driver that cannot map the k-th chunk: the borrow fails and
//       every chunk that was taken goes back (the CPU fallback is then the caller's, and the tier is as it was);
//   (d) an exception during the encode: the RAII scope releases everything on the way out;
//   (e) several sequential requests reusing one reserved range: the same base every time, 0 chunks leaked between them.

#include "ling32_vision_gpu.hpp"   // vision_gpu_weights_bytes / vision_gpu_scratch_bytes / VisionCfg
#include "strata/core/vmm_lease.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;
int64_t g_map_fail_at = -1;   // the absolute chunk index the driver refuses to map (once); -1: it maps everything
int64_t g_dry_callbacks = 0;  // the lease's callback returned 0 in the middle of a run: a bug, must stay 0

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                  \
            ++g_failures;                                                                \
        }                                                                                \
    } while (false)

#define CHECK_EQ(a, b)                                                                        \
    do {                                                                                      \
        ++g_checks;                                                                           \
        const auto _va = (a);                                                                 \
        const auto _vb = (b);                                                                 \
        if (!(_va == _vb)) {                                                                  \
            std::printf("FAIL %s:%d  %s == %s  (%lld vs %lld)\n", __FILE__, __LINE__, #a, #b, \
                        static_cast<long long>(_va), static_cast<long long>(_vb));            \
            ++g_failures;                                                                     \
        }                                                                                     \
    } while (false)

// ------------------------------------------------------------------------------------ the driver's side, faked
/// Mimics core::VmmRange: reserve() takes addresses, map_range() maps a run from a per-chunk callback, unmap() gives the
/// handle back, release() frees what is still mapped.  g_map_fail_at makes the k-th map fail, the halfway case.
class FakeRange {
public:
    FakeRange() = default;
    ~FakeRange() { release(); }
    FakeRange(const FakeRange&) = delete;
    FakeRange& operator=(const FakeRange&) = delete;

    bool reserve(uint64_t bytes) {
        release();
        if (bytes == 0) return false;
        n_ = static_cast<int64_t>((bytes + gran_ - 1) / gran_);
        buf_.reset(new uint8_t[static_cast<size_t>(n_ * gran_)]);
        h_.assign(static_cast<size_t>(n_), 0);
        return true;
    }
    void release() {
        if (!buf_) return;
        for (unsigned long long v : h_) freed_on_release_ += v != 0;   // what the driver would free: must stay 0
        buf_.reset();
        h_.clear();
        n_ = 0;
    }
    uint8_t* base() const { return buf_.get(); }
    int64_t chunks() const { return n_; }
    bool mapped(int64_t i) const { return i >= 0 && i < n_ && h_[static_cast<size_t>(i)] != 0; }

    template <class Take>
    bool map_range(int64_t lo, int64_t hi, Take take) {
        lo = lo < 0 ? 0 : lo;
        hi = hi > n_ ? n_ : hi;
        for (int64_t i = lo; i < hi; ++i) {
            if (mapped(i)) continue;
            if (g_map_fail_at >= 0 && i == g_map_fail_at) {   // the driver is out of memory / of address space here
                g_map_fail_at = -1;
                return false;
            }
            const unsigned long long h = take();
            if (h == 0) {   // the caller ran out of handles mid-run: a bug in the lease, never a driver state
                ++g_dry_callbacks;
                return false;
            }
            h_[static_cast<size_t>(i)] = h;
            ++maps_;
        }
        return true;
    }
    unsigned long long unmap(int64_t i) {
        if (!mapped(i)) return 0;
        const unsigned long long h = h_[static_cast<size_t>(i)];
        h_[static_cast<size_t>(i)] = 0;
        ++unmaps_;
        return h;
    }
    int64_t mapped_count() const {
        int64_t n = 0;
        for (unsigned long long h : h_) n += h != 0;
        return n;
    }

    uint64_t gran_ = 2ull << 20;
    int64_t maps_ = 0, unmaps_ = 0, freed_on_release_ = 0;

private:
    std::unique_ptr<uint8_t[]> buf_;
    std::vector<unsigned long long> h_;
    int64_t n_ = 0;
};

/// Mimics q4lite::ChunkPool / ElasticExperts: take(n) hands over n handles of physical 2 MiB chunks, give() takes them
/// back.  Strict on purpose: a handle it never lent, or one it already has back, is a leak or a double-free in the caller.
class FakeSource {
public:
    FakeSource(int64_t chunks, uint64_t gran) : gran_(gran) {
        for (int64_t i = 0; i < chunks; ++i) free_.insert(0x1000ull + static_cast<unsigned long long>(i) * 0x1000ull);
        all_ = free_;
    }
    uint64_t granularity() const { return gran_; }

    bool take(int64_t n, std::vector<unsigned long long>& out) {
        ++take_calls_;
        if (n <= 0) return true;
        if (short_by_ > 0) {   // the tier can free only part of what was asked: its coldest experts are in use elsewhere
            const int64_t got = n > short_by_ ? n - short_by_ : 0;
            for (int64_t i = 0; i < got; ++i) out.push_back(pop_free());
            short_by_ = 0;
            return false;
        }
        if (static_cast<int64_t>(free_.size()) < n) return false;
        for (int64_t i = 0; i < n; ++i) out.push_back(pop_free());
        return true;
    }
    void give(const std::vector<unsigned long long>& chunks) {
        ++give_calls_;
        for (unsigned long long h : chunks) {
            if (all_.count(h) == 0) {
                std::printf("FAIL give() of a handle the source never lent: %llx\n", h);
                ++g_failures;
                continue;
            }
            if (free_.count(h) != 0) {
                std::printf("FAIL give() twice of %llx\n", h);
                ++g_failures;
                continue;
            }
            free_.insert(h);
            ++returned_;
        }
    }
    int64_t lent() const { return static_cast<int64_t>(all_.size() - free_.size()); }   // out on loan right now
    int64_t returned() const { return returned_; }
    int64_t free_count() const { return static_cast<int64_t>(free_.size()); }
    bool intact() const { return free_ == all_; }   // every handle back, none twice

    int64_t short_by_ = 0;   // the next take() hands over n - short_by_ handles and returns false
    int64_t take_calls_ = 0, give_calls_ = 0;

private:
    unsigned long long pop_free() {
        const unsigned long long h = *free_.begin();
        free_.erase(free_.begin());
        return h;
    }
    uint64_t gran_;
    std::set<unsigned long long> free_, all_;
    int64_t returned_ = 0;
};

using Lease = strata::core::VmmLease<FakeRange, FakeSource>;

// ------------------------------------------------------------------------------------ (a) the byte arithmetic
// An independent per-tensor table of what VisionGpu::load_locked uploads, in bytes, each tensor 256-byte aligned.
uint64_t reference_weights_bytes(const strata::ling32::VisionCfg& c) {
    const uint64_t D = static_cast<uint64_t>(c.hidden), F = static_cast<uint64_t>(c.ffn);
    const uint64_t MD = static_cast<uint64_t>(c.merged_dim()), MID = static_cast<uint64_t>(c.mid()), O = static_cast<uint64_t>(c.out_dim);
    const uint64_t PS = static_cast<uint64_t>(c.pos_side), PV = static_cast<uint64_t>(c.patch_vals());
    struct T {
        uint64_t elems, wid;   // element count and bytes per element
    };
    const T per_block[] = {{D, 4}, {D, 4}, {D, 4}, {D, 4},                        // norm1.w, norm1.b, norm2.w, norm2.b (f32)
                           {3 * D, 4}, {D, 4}, {F, 4}, {D, 4},                    // qkv.b, proj.b, fc1.b, fc2.b (f32)
                           {3 * D * D, 2}, {D * D, 2}, {F * D, 2}, {D * F, 2}};   // the four BF16 matrices
    const T top[] = {{D * PV, 2}, {D, 4}, {PS * PS * D, 2}, {D, 4}, {D, 4}, {MID * MD, 2}, {MID, 4}, {O * MID, 2}, {O, 4}};
    const auto align = [](uint64_t n) { return (n + 255) & ~static_cast<uint64_t>(255); };
    uint64_t total = 0;
    for (const T& t : top) total += align(t.elems * t.wid);
    for (uint64_t il = 0; il < static_cast<uint64_t>(c.depth); ++il)
        for (const T& t : per_block) total += align(t.elems * t.wid);
    return total;
}

void test_bytes(const strata::ling32::VisionCfg& c, const char* name) {
    const uint64_t w = strata::ling32::vision_gpu_weights_bytes(c);
    CHECK_EQ(w, reference_weights_bytes(c));
    CHECK_EQ(w % 256, 0);   // every tensor is 256-byte aligned

    const uint64_t D = static_cast<uint64_t>(c.hidden), F = static_cast<uint64_t>(c.ffn);
    // what the old device_need_bytes counted: 2 bytes per element for the four matrices of a block, nothing else
    const uint64_t old_style = 2ull * (static_cast<uint64_t>(c.depth) * (3ull * D * D + D * D + 2ull * D * F) + static_cast<uint64_t>(c.pos_side) * c.pos_side * D +
                                      static_cast<uint64_t>(c.mid()) * static_cast<uint64_t>(c.merged_dim()) + static_cast<uint64_t>(c.out_dim) * static_cast<uint64_t>(c.mid()));
    CHECK(w > old_style);
    const uint64_t per_block_f32 = 4ull * D * 4 + (3ull * D + D + F + D) * 4;   // the two norms and the four biases of a block
    CHECK(w >= old_style + per_block_f32);                                    // now in, as float32
    CHECK(w >= old_style + D * static_cast<uint64_t>(c.patch_vals()) * 2);    // patch_embed's kernel, now in

    // the activations of one picture, and one at the reader's whole budget
    const uint64_t s_full = strata::ling32::vision_gpu_scratch_bytes(c, 1024);
    const uint64_t s_min = strata::ling32::vision_gpu_scratch_bytes(c, 64);
    CHECK(s_full > s_min);
    const uint64_t S = 1024ull * c.merge * c.merge;
    CHECK_EQ(s_full, 4ull * S * (3ull * D + 3ull * D + static_cast<uint64_t>(c.ffn) + static_cast<uint64_t>(c.patch_vals())) +
                        4ull * 1024ull * (static_cast<uint64_t>(c.mid()) + static_cast<uint64_t>(c.out_dim)) + 8ull * S);
    std::printf("  %s: weights %llu MiB, activations of a 64-token picture %llu MiB and of a 1024-token one %llu MiB\n", name, static_cast<unsigned long long>(w >> 20),
                static_cast<unsigned long long>(s_min >> 20), static_cast<unsigned long long>(s_full >> 20));
}

// ------------------------------------------------------------------------------------ (b) borrow and release
void test_borrow_release() {
    const uint64_t gran = 2ull << 20;
    FakeSource src(64, gran);
    Lease lease;
    std::string why;
    CHECK(lease.init(&src, 96 * gran, why));   // 96 chunks of addresses, nothing mapped, nothing lent
    CHECK_EQ(src.lent(), 0);
    CHECK_EQ(lease.borrowed_chunks(), 0);
    CHECK_EQ(lease.va_chunks(), 96);
    CHECK(lease.base() != nullptr);

    uint8_t* p = nullptr;
    int64_t got = 0;
    CHECK(lease.borrow(0, 40 * gran + 1, "weights", p, got, why));   // 41 chunks: a partial chunk rounds up
    CHECK_EQ(got, 41);
    CHECK(p == lease.base());
    CHECK_EQ(src.lent(), 41);
    CHECK_EQ(lease.borrowed_chunks(), 41);
    std::memset(p, 0xAB, 40 * gran);   // the range is writable (a fake range over a real buffer)

    uint8_t* q = nullptr;
    int64_t got2 = 0;
    CHECK(lease.borrow(41, 8 * gran, "activations", q, got2, why));
    CHECK_EQ(got2, 8);
    CHECK(q == lease.base() + 41 * gran);
    CHECK_EQ(lease.borrowed_chunks(), 49);
    CHECK_EQ(src.lent(), 49);

    int64_t got3 = 0;
    uint8_t* p3 = nullptr;
    CHECK(!lease.borrow(40, gran, "overlap", p3, got3, why));   // a run that is already lent cannot be lent twice
    CHECK_EQ(got3, 0);
    CHECK_EQ(lease.borrowed_chunks(), 49);
    CHECK_EQ(src.lent(), 49);

    CHECK_EQ(lease.release_at(41), 8);
    CHECK_EQ(lease.borrowed_chunks(), 41);
    CHECK_EQ(src.lent(), 41);
    CHECK_EQ(lease.released_chunks(), 8);
    CHECK_EQ(lease.release_at(0), 41);
    CHECK_EQ(lease.borrowed_chunks(), 0);
    CHECK_EQ(src.lent(), 0);
    CHECK(src.intact());
    CHECK_EQ(lease.released_chunks(), 49);
    CHECK_EQ(lease.release_at(0), 0);   // idempotent
    CHECK_EQ(src.lent(), 0);
    lease.shutdown();
    CHECK(lease.base() == nullptr);
    CHECK(src.intact());
}

// ------------------------------------------------------------------------------------ (c) a failure hands everything back
void test_partial_take() {
    const uint64_t gran = 2ull << 20;
    FakeSource src(64, gran);
    Lease lease;
    std::string why;
    CHECK(lease.init(&src, 32 * gran, why));

    uint8_t* p = nullptr;
    int64_t got = 0;
    src.short_by_ = 3;   // the tier can free only 9 of the 12 chunks this picture needs
    CHECK(!lease.borrow(0, 12 * gran, "weights", p, got, why));
    CHECK(p == nullptr);
    CHECK_EQ(got, 0);
    CHECK_EQ(lease.borrowed_chunks(), 0);
    CHECK_EQ(src.lent(), 0);
    CHECK(src.intact());   // the 9 it did hand over came straight back
    CHECK(why.find("cannot lend") != std::string::npos);

    // the lease is still usable: the next picture meets a tier that can pay
    CHECK(lease.borrow(0, 12 * gran, "weights", p, got, why));
    CHECK_EQ(got, 12);
    CHECK_EQ(lease.release_at(0), 12);
    CHECK(src.intact());
}

void test_map_failure() {
    const uint64_t gran = 2ull << 20;
    FakeSource src(64, gran);
    Lease lease;
    std::string why;
    CHECK(lease.init(&src, 64 * gran, why));

    uint8_t* p = nullptr;
    int64_t got = 0;
    CHECK(lease.borrow(0, 20 * gran, "weights", p, got, why));   // the weights first, as the encoder does
    CHECK_EQ(got, 20);
    CHECK_EQ(src.lent(), 20);

    g_map_fail_at = 27;   // the driver cannot map the 7th chunk of the activations (20 + 7)
    uint8_t* q = nullptr;
    int64_t got2 = 0;
    CHECK(!lease.borrow(20, 16 * gran, "activations", q, got2, why));
    CHECK(q == nullptr);
    CHECK_EQ(got2, 0);
    CHECK_EQ(src.lent(), 20);              // the 16 it borrowed, of which 7 were mapped, all went back
    CHECK_EQ(lease.borrowed_chunks(), 20);  // the weights' run is untouched
    CHECK(why.find("cannot map") != std::string::npos);
    CHECK_EQ(g_dry_callbacks, 0);

    CHECK_EQ(lease.release_at(0), 20);
    CHECK_EQ(src.lent(), 0);
    CHECK(src.intact());
}

// ------------------------------------------------------------------------------------ (d) an exception releases the lease
struct ScopedRun {   // what q4lite's GpuBatch does around one request's pictures
    Lease* lease;
    int64_t at;
    ~ScopedRun() { lease->release_at(at); }
};

void test_exception_releases() {
    const uint64_t gran = 2ull << 20;
    FakeSource src(64, gran);
    Lease lease;
    std::string why;
    CHECK(lease.init(&src, 32 * gran, why));

    bool threw = false;
    try {
        uint8_t* p = nullptr;
        int64_t got = 0;
        CHECK(lease.borrow(0, 6 * gran, "weights", p, got, why));
        ScopedRun weights{&lease, 0};
        {
            uint8_t* q = nullptr;
            int64_t got2 = 0;
            CHECK(lease.borrow(6, 3 * gran, "activations", q, got2, why));
            ScopedRun activations{&lease, 6};
            CHECK_EQ(src.lent(), 9);
            throw std::runtime_error("a kernel reported a fault");
        }
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    CHECK_EQ(lease.borrowed_chunks(), 0);   // both runs went back on the way out
    CHECK_EQ(src.lent(), 0);
    CHECK(src.intact());
    CHECK_EQ(lease.released_chunks(), 9);
}

// ------------------------------------------------------------------------------------ (e) sequential requests, one VA
void test_sequential_requests() {
    const uint64_t gran = 2ull << 20;
    FakeSource src(128, gran);
    Lease lease;
    std::string why;
    CHECK(lease.init(&src, 96 * gran, why));
    uint8_t* base0 = lease.base();
    CHECK(base0 != nullptr);
    const int sizes[] = {41, 41, 12, 51, 3, 41, 96};
    int64_t total_released = 0;   // the weights' runs and the scratch's, every chunk that went back over the whole run
    for (int rep = 0; rep < 6; ++rep) {
        for (int n : sizes) {
            uint8_t* p = nullptr;
            int64_t got = 0;
            std::string err;
            if (!lease.borrow(0, static_cast<uint64_t>(n) * gran, "weights", p, got, err)) continue;
            CHECK_EQ(got, n);
            CHECK(p == base0);   // the same addresses every request: every pointer the encoder stored stays valid
            uint8_t* q = nullptr;
            int64_t got2 = 0;
            if (lease.borrow(n, 20 * gran, "activations", q, got2, err)) {   // 96 + 20 does not fit: that one is refused
                CHECK_EQ(got2, 20);
                CHECK_EQ(lease.release_at(n), 20);
                total_released += 20;
            }
            CHECK_EQ(lease.release_at(0), n);
            total_released += n;
            CHECK_EQ(lease.borrowed_chunks(), 0);
            CHECK_EQ(src.lent(), 0);
            CHECK(src.intact());   // not one chunk left behind, request after request
        }
    }
    CHECK(total_released > 0);
    CHECK_EQ(lease.released_chunks(), total_released);
    CHECK_EQ(lease.va_chunks(), 96);
    lease.shutdown();
    CHECK(src.intact());
}

// ------------------------------------------------------------------------------------ the sizes a real request asks for
void test_chunk_math() {
    strata::ling32::VisionCfg c;   // Qwen4-35B-A3B-Vision (qwen4_vision_27L_patch16): 27 blocks, hidden 1152, ffn 4304, merge 2
    c.qwen = true;
    c.mid_dim = 4608;
    const uint64_t gran = 2ull << 20;
    const uint64_t w = strata::ling32::vision_gpu_weights_bytes(c);
    const uint64_t s = strata::ling32::vision_gpu_scratch_bytes(c, 1024);
    const uint64_t w_chunks = (w + gran - 1) / gran;
    const uint64_t a_chunks = (s + gran - 1) / gran;
    FakeSource src(1024, gran);
    Lease lease;
    std::string why;
    CHECK(lease.init(&src, (w_chunks + a_chunks + 2) * gran, why));   // what Q4Vision::ondemand_va_bytes reserves
    CHECK_EQ(src.lent(), 0);                                          // addresses only: 0 bytes of the card
    CHECK_EQ(lease.va_chunks(), static_cast<int64_t>(w_chunks + a_chunks + 2));

    uint8_t* p = nullptr;
    int64_t got = 0;
    CHECK(lease.borrow(0, w, "vision weights", p, got, why));
    CHECK_EQ(got, static_cast<int64_t>(w_chunks));
    uint8_t* q = nullptr;
    int64_t got2 = 0;
    CHECK(lease.borrow(got, s, "vision activations", q, got2, why));
    CHECK_EQ(got2, static_cast<int64_t>(a_chunks));
    CHECK_EQ(lease.release_at(got), static_cast<int64_t>(a_chunks));   // the picture's scratch goes back first
    CHECK_EQ(lease.release_at(0), static_cast<int64_t>(w_chunks));     // then the weights
    CHECK(src.intact());
    std::printf("  Qwen4 vision tower: weights %llu MiB (%llu chunks), a 1024-token picture's activations %llu MiB (%llu chunks), range %llu MiB\n",
                static_cast<unsigned long long>(w >> 20), static_cast<unsigned long long>(w_chunks), static_cast<unsigned long long>(s >> 20),
                static_cast<unsigned long long>(a_chunks), static_cast<unsigned long long>(((w_chunks + a_chunks + 2) * gran) >> 20));
}

}  // namespace

int main() {
    std::printf("vision on-demand: the VMM lease without a card\n");
    std::printf("(a) the byte arithmetic\n");
    strata::ling32::VisionCfg ling;   // the Ling geometry (no mid_dim) and the Qwen4 one (mid_dim 4608)
    test_bytes(ling, "Ling-3.2-Air-Vision");
    strata::ling32::VisionCfg qwen = ling;
    qwen.qwen = true;
    qwen.mid_dim = 4608;
    test_bytes(qwen, "Qwen4-35B-A3B-Vision");
    std::printf("(b) borrow and release\n");
    test_borrow_release();
    std::printf("(c) a tier that cannot pay, and a driver that cannot map\n");
    test_partial_take();
    test_map_failure();
    std::printf("(c') the chunk arithmetic of a real request\n");
    test_chunk_math();
    std::printf("(d) an exception during the encode\n");
    test_exception_releases();
    std::printf("(e) sequential requests on one reserved range\n");
    test_sequential_requests();
    std::printf("%s: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
