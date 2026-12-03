// Staged DEVICE_LOCAL GPU address arena (src/arena_staging.h) without a GPU: policy selection across ReBAR,
// BAR-restricted discrete GPU (256 MiB BAR1), and UMA/iGPU memory layouts, plus exact byte-range dirty tracking,
// coalescing, requeue, persistent mapped ranges, and readback subtraction.
// No game data.
#include "../src/arena_staging.h"
#include "../shims/d3d12_title_buffer_windows.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <map>
#include <thread>
#include <vector>

#define CHECK(condition)                                                 \
    do {                                                                 \
        if (!(condition)) {                                              \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
            return 1;                                                    \
        }                                                                \
    } while (0)

using namespace leonida;

namespace {

constexpr VkDeviceSize MiB = kArenaMiB;
constexpr VkDeviceSize GiB = 1024 * MiB;

// Synthetic RTX 3090 without Resizable BAR:
//   heap 0: 24 GiB DEVICE_LOCAL (type 0: DEVICE_LOCAL)
//   heap 1: 48 GiB system RAM   (type 1: HOST_VISIBLE | HOST_COHERENT, type 2: + HOST_CACHED)
//   heap 2: 246 MiB BAR1        (type 3: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT)
VkPhysicalDeviceMemoryProperties make_non_rebar_discrete() {
    VkPhysicalDeviceMemoryProperties m{};
    m.memoryHeapCount = 3;
    m.memoryHeaps[0] = {24 * GiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    m.memoryHeaps[1] = {48 * GiB, 0};
    m.memoryHeaps[2] = {246 * MiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    m.memoryTypeCount = 4;
    m.memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
    m.memoryTypes[1] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1};
    m.memoryTypes[2] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                            VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                        1};
    m.memoryTypes[3] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        2};
    return m;
}

// Synthetic ReBAR discrete GPU:
//   heap 0: 24 GiB DEVICE_LOCAL (type 0: DEVICE_LOCAL, type 2: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT)
//   heap 1: 48 GiB system RAM   (type 1: HOST_VISIBLE | HOST_COHERENT)
VkPhysicalDeviceMemoryProperties make_rebar_discrete() {
    VkPhysicalDeviceMemoryProperties m{};
    m.memoryHeapCount = 2;
    m.memoryHeaps[0] = {24 * GiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    m.memoryHeaps[1] = {48 * GiB, 0};
    m.memoryTypeCount = 3;
    m.memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
    m.memoryTypes[1] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1};
    m.memoryTypes[2] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        0};
    return m;
}

// Synthetic UMA / integrated GPU (or software driver): single DEVICE_LOCAL | HOST_VISIBLE heap.
VkPhysicalDeviceMemoryProperties make_uma() {
    VkPhysicalDeviceMemoryProperties m{};
    m.memoryHeapCount = 1;
    m.memoryHeaps[0] = {16 * GiB, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    m.memoryTypeCount = 1;
    m.memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        0};
    return m;
}

int test_mode_parsing() {
    CHECK(parse_arena_staging_mode(nullptr) == ArenaStagingMode::auto_mode);
    CHECK(parse_arena_staging_mode("") == ArenaStagingMode::auto_mode);
    CHECK(parse_arena_staging_mode("auto") == ArenaStagingMode::auto_mode);
    CHECK(parse_arena_staging_mode("AUTO") == ArenaStagingMode::auto_mode);
    CHECK(parse_arena_staging_mode("1") == ArenaStagingMode::force);
    CHECK(parse_arena_staging_mode("on") == ArenaStagingMode::force);
    CHECK(parse_arena_staging_mode("TRUE") == ArenaStagingMode::force);
    CHECK(parse_arena_staging_mode("0") == ArenaStagingMode::off);
    CHECK(parse_arena_staging_mode("off") == ArenaStagingMode::off);
    CHECK(parse_arena_staging_mode("False") == ArenaStagingMode::off);
    CHECK(parse_arena_staging_mode("weird") == ArenaStagingMode::auto_mode);
    return 0;
}

int test_decision_policy() {
    const VkMemoryRequirements req_4g{4094 * MiB, 256, 0xffffffffu};
    const VkMemoryRequirements req_128m{128 * MiB, 256, 0xffffffffu};

    // Non-ReBAR discrete GPU: 4 GiB does not fit in 246 MiB BAR1 -> auto enables staged VRAM + sysmem mirror.
    {
        const auto mem = make_non_rebar_discrete();
        const auto d = decide_arena_staging(nullptr, mem, req_4g);
        CHECK(d.use_staged);
        CHECK(d.device_memory_type == 0u);  // pure DEVICE_LOCAL VRAM (heap 0)
        CHECK(d.host_memory_type == 1u);    // sysmem HOST_VISIBLE | HOST_COHERENT (heap 1, NOT BAR1)

        // Explicit off disables staging even on non-ReBAR.
        const auto off = decide_arena_staging("0", mem, req_4g);
        CHECK(!off.use_staged);

        // A small 128 MiB arena fits inside the 246 MiB BAR1 heap -> auto keeps zero-copy single buffer.
        const auto small_auto = decide_arena_staging(nullptr, mem, req_128m);
        CHECK(!small_auto.use_staged);

        // Explicit force on small arena still picks pure DEVICE_LOCAL (type 0) + sysmem (type 1), never BAR1.
        const auto small_force = decide_arena_staging("1", mem, req_128m);
        CHECK(small_force.use_staged);
        CHECK(small_force.device_memory_type == 0u);
        CHECK(small_force.host_memory_type == 1u);

        // If the VRAM heap is too small (e.g. 2 GiB VRAM card asked for 4 GiB arena), fall back cleanly.
        auto tiny_vram = mem;
        tiny_vram.memoryHeaps[0].size = 2 * GiB;
        CHECK(!decide_arena_staging(nullptr, tiny_vram, req_4g).use_staged);
        CHECK(!decide_arena_staging("1", tiny_vram, req_4g).use_staged);
    }

    // ReBAR discrete GPU: auto keeps zero-copy DEVICE_LOCAL | HOST_VISIBLE; force enables staged VRAM + sysmem.
    {
        const auto mem = make_rebar_discrete();
        CHECK(!decide_arena_staging(nullptr, mem, req_4g).use_staged);

        const auto forced = decide_arena_staging("1", mem, req_4g);
        CHECK(forced.use_staged);
        CHECK(forced.device_memory_type == 0u);  // pure DEVICE_LOCAL
        CHECK(forced.host_memory_type == 1u);    // sysmem, not VRAM

        // When driver excludes BAR type from memoryTypeBits on large buffer, auto falls back to staged VRAM.
        VkMemoryRequirements no_bar_bit = req_4g;
        no_bar_bit.memoryTypeBits = (1u << 0) | (1u << 1);
        const auto no_bar = decide_arena_staging(nullptr, mem, no_bar_bit);
        CHECK(no_bar.use_staged);
        CHECK(no_bar.device_memory_type == 0u);
        CHECK(no_bar.host_memory_type == 1u);
    }

    // UMA / iGPU: auto never stages (already DEVICE_LOCAL | HOST_VISIBLE); force allows testing the staging path.
    {
        const auto mem = make_uma();
        CHECK(!decide_arena_staging(nullptr, mem, req_4g).use_staged);
        const auto forced = decide_arena_staging("1", mem, req_4g);
        CHECK(forced.use_staged);
        CHECK(forced.device_memory_type == 0u);
        CHECK(forced.host_memory_type == 0u);
    }

    // Separate device vs host requirements (staging buffer only needs TRANSFER_SRC | TRANSFER_DST).
    {
        const auto mem = make_non_rebar_discrete();
        VkMemoryRequirements dev_req{4094 * MiB, 256, 1u << 0};   // device buffer only accepts type 0
        VkMemoryRequirements host_req{4094 * MiB, 256, 1u << 1};  // staging buffer accepts type 1
        const auto d = decide_arena_staging(nullptr, mem, dev_req, host_req);
        CHECK(d.use_staged);
        CHECK(d.device_memory_type == 0u);
        CHECK(d.host_memory_type == 1u);
    }
    return 0;
}

int test_exact_byte_dirty_coalescing() {
    ArenaStaging s;
    s.init(64 * 1024);
    std::vector<VkBufferCopy> out;
    CHECK(!s.drain(out) && out.empty());

    // Exact byte granularity: two disjoint 8-byte writes on the same 4 KiB page stay separate (must NOT round to page).
    s.mark(0x100, 8);
    s.mark(0x120, 8);
    CHECK(s.drain(out));
    CHECK(out.size() == 2);
    CHECK(out[0].srcOffset == 0x100 && out[0].dstOffset == 0x100 && out[0].size == 8);
    CHECK(out[1].srcOffset == 0x120 && out[1].dstOffset == 0x120 && out[1].size == 8);
    CHECK(!s.drain(out));

    // Adjacent, overlapping, out-of-order, and clamped writes coalesce cleanly.
    s.mark(500, 100);          // [500, 600)
    s.mark(600, 50);           // adjacent -> [500, 650)
    s.mark(100, 40);           // [100, 140)
    s.mark(120, 80);           // overlap -> [100, 200)
    s.mark(64 * 1024 - 16, 64);  // clamped -> [65520, 65536)
    s.mark(64 * 1024, 32);     // past end -> ignored
    s.mark(300, 0);            // empty -> ignored
    CHECK(s.drain(out));
    CHECK(out.size() == 3);
    CHECK(out[0].srcOffset == 100 && out[0].size == 100);
    CHECK(out[1].srcOffset == 500 && out[1].size == 150);
    CHECK(out[2].srcOffset == 64 * 1024 - 16 && out[2].size == 16);

    // Stats track flushes, regions, and bytes.
    const auto st = s.stats();
    CHECK(st.flushes == 2);
    CHECK(st.regions == 5);
    CHECK(st.bytes == 16 + 100 + 150 + 16);

    // Requeue restores copies after a failed submit and merges with subsequent marks.
    s.requeue(out);
    s.mark(200, 50);  // extends [100, 200) to [100, 250)
    std::vector<VkBufferCopy> retry;
    CHECK(s.drain(retry));
    CHECK(retry.size() == 3);
    CHECK(retry[0].srcOffset == 100 && retry[0].size == 150);
    CHECK(retry[1].srcOffset == 500 && retry[1].size == 150);
    CHECK(retry[2].srcOffset == 64 * 1024 - 16 && retry[2].size == 16);
    return 0;
}

int test_mapped_ranges_and_readback_subtract() {
    ArenaStaging s;
    s.init(16 * 1024);

    // Nested Map() refcounting: stays active until both unmaps.
    s.track_mapped(4096, 1024);
    s.track_mapped(4096, 1024);
    std::vector<VkBufferCopy> out;
    CHECK(s.drain(out));
    CHECK(out.size() == 1 && out[0].srcOffset == 4096 && out[0].size == 1024);
    // Persistent map drains again on the next submission even with no new mark().
    CHECK(s.drain(out));
    CHECK(out.size() == 1 && out[0].srcOffset == 4096 && out[0].size == 1024);

    s.untrack_mapped(4096, 1024);
    CHECK(s.drain(out));  // still 1 ref active
    CHECK(out.size() == 1);

    // subtract_dirty must protect both pending dirty writes and active mapped ranges from GPU->host readbacks.
    s.mark(100, 50);   // [100, 150) dirty
    s.mark(300, 200);  // [300, 500) dirty
    std::vector<VkBufferCopy> rb{
        {0, 0, 400},        // split around [100, 150) and clipped at 300 -> [0, 100), [150, 300)
        {350, 350, 100},    // fully eclipsed by [300, 500) -> dropped
        {450, 450, 150},    // clipped at front -> [500, 600)
        {4000, 4000, 2000}  // split around active mapped [4096, 5120) -> [4000, 4096), [5120, 6000)
    };
    s.subtract_dirty(rb);
    CHECK(rb.size() == 5);
    CHECK(rb[0].srcOffset == 0 && rb[0].size == 100);
    CHECK(rb[1].srcOffset == 150 && rb[1].size == 150);
    CHECK(rb[2].srcOffset == 500 && rb[2].size == 100);
    CHECK(rb[3].srcOffset == 4000 && rb[3].size == 96);
    CHECK(rb[4].srcOffset == 5120 && rb[4].size == 880);

    s.note_readback(rb);
    const auto st = s.stats();
    CHECK(st.readbacks == 1);
    CHECK(st.readback_regions == 5);
    CHECK(st.readback_bytes == 100 + 150 + 100 + 96 + 880);

    s.untrack_mapped(4096, 1024);
    CHECK(s.drain(out));  // drains only the two mark() spans now
    CHECK(out.size() == 2);
    CHECK(!s.drain(out));
    return 0;
}

int test_compaction_under_many_small_marks() {
    ArenaStaging s;
    s.init(4 * MiB);
    // Exceed kCompactThreshold (4096) with out-of-order adjacent 32-byte descriptor slots.
    for (int i = 0; i < 6000; ++i) {
        const VkDeviceSize off = static_cast<VkDeviceSize>((i & 1) ? i : (5998 - i)) * 32;
        s.mark(off, 32);
    }
    std::vector<VkBufferCopy> out;
    CHECK(s.drain(out));
    CHECK(out.size() == 1);
    CHECK(out[0].srcOffset == 0 && out[0].size == 6000 * 32);
    return 0;
}

int test_staged_slab_budget_and_reclamation() {
    using leonida::memory_breakdown::Consumer;
    struct MockVk {
        std::vector<std::uint64_t> buf_sizes;
        std::vector<std::vector<std::uint8_t>> mem_storage;
        std::vector<std::size_t> buf_binds;
        std::size_t live_buffers = 0;
        std::size_t live_memories = 0;
        bool fail_next_map = false;

        VkResult vkCreateBuffer(VkDevice, const VkBufferCreateInfo* info, const VkAllocationCallbacks*,
                                VkBuffer* out) {
            buf_sizes.push_back(info->size);
            buf_binds.push_back(0);
            *out = reinterpret_cast<VkBuffer>(static_cast<std::uintptr_t>(buf_sizes.size()));
            ++live_buffers;
            return VK_SUCCESS;
        }
        void vkDestroyBuffer(VkDevice, VkBuffer b, const VkAllocationCallbacks*) {
            if (b && live_buffers) --live_buffers;
        }
        void vkGetBufferMemoryRequirements(VkDevice, VkBuffer b, VkMemoryRequirements* req) {
            const auto idx = reinterpret_cast<std::uintptr_t>(b) - 1;
            req->size = buf_sizes[idx];
            req->alignment = 64;
            req->memoryTypeBits = 0x3u;  // bit 0 = VRAM, bit 1 = host cached
        }
        VkResult vkBindBufferMemory(VkDevice, VkBuffer b, VkDeviceMemory, VkDeviceSize) {
            const auto idx = reinterpret_cast<std::uintptr_t>(b) - 1;
            ++buf_binds[idx];
            return buf_binds[idx] == 1 ? VK_SUCCESS : VK_ERROR_UNKNOWN;
        }
        VkResult vkMapMemory(VkDevice, VkDeviceMemory m, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void** out) {
            if (fail_next_map) {
                fail_next_map = false;
                return VK_ERROR_MEMORY_MAP_FAILED;
            }
            const auto idx = reinterpret_cast<std::uintptr_t>(m) - 1;
            *out = mem_storage[idx].data();
            return VK_SUCCESS;
        }
        void vkUnmapMemory(VkDevice, VkDeviceMemory) {}
        void vkFreeMemory(VkDevice, VkDeviceMemory m, const VkAllocationCallbacks*) {
            if (m && live_memories) --live_memories;
        }
        static VkDeviceAddress get_bda(VkDevice, const VkBufferDeviceAddressInfo* info) {
            const auto idx = reinterpret_cast<std::uintptr_t>(info->buffer);
            return 0x100000000ull + idx * (128ull << 20);
        }
        VkDeviceAddress (*vkGetBufferDeviceAddress)(VkDevice, const VkBufferDeviceAddressInfo*) = &get_bda;
    };
    struct MockContext {
        MockVk vk;
    };
    struct MockDevice {
        MockContext ctx;
        MockContext* context = &ctx;
        struct {
            VkDevice device = nullptr;
        } info;
        struct {
            VkDeviceAddress address = 0x100000000ull;
        } arena;
        VkPhysicalDeviceMemoryProperties memory{};
        std::size_t vram_owner_hits = 0;
        std::size_t staging_owner_hits = 0;

        MockDevice() {
            memory.memoryTypeCount = 2;
            memory.memoryHeapCount = 2;
            memory.memoryHeaps[0] = {24ull << 30, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
            memory.memoryHeaps[1] = {64ull << 30, 0};
            memory.memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
            memory.memoryTypes[1] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                     1};
        }
        void share(VkBufferCreateInfo&) const {}
        bool vsharp_offsets_signed() const { return false; }
        VkDeviceMemory allocate(const VkMemoryRequirements& req, VkMemoryPropertyFlags required,
                                VkMemoryPropertyFlags /*preferred*/, VkMemoryPropertyFlags* chosen,
                                bool /*device_local*/) {
            if (required & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                if (leonida::memory_breakdown::current_owner() == Consumer::windows) ++vram_owner_hits;
                if (chosen) *chosen = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                ctx.vk.mem_storage.emplace_back(1);  // VRAM doesn't need host backing
            } else {
                if (leonida::memory_breakdown::current_owner() == Consumer::staging) ++staging_owner_hits;
                if (chosen)
                    *chosen = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                              VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
                ctx.vk.mem_storage.emplace_back(64);
            }
            ++ctx.vk.live_memories;
            return reinterpret_cast<VkDeviceMemory>(static_cast<std::uintptr_t>(ctx.vk.mem_storage.size()));
        }
        void invalidate_backed_table() {}
    };

    MockDevice dev;
    rt::d3d12::TitleBufferWindows pool;
    pool.set_staged(true);
    // Cap = 256 MiB total -> fits at most TWO 64 MiB staged slabs (2 * (64 MiB VRAM + 64 MiB staging) = 256 MiB).
    constexpr VkDeviceSize kCap = 256ull << 20;
    VkDeviceSize off1 = 0, off2 = 0, off3 = 0;
    std::uint8_t *m1 = nullptr, *m2 = nullptr, *m3 = nullptr;
    bool at_cap = false;

    // 1st staged slab (64 MiB VRAM + 64 MiB staging = 128 MiB reserved).
    CHECK(pool.allocate(dev, 40ull << 20, off1, m1, false, kCap, &at_cap));
    CHECK(!at_cap);
    CHECK(pool.reserved() == (128ull << 20));
    CHECK(dev.vram_owner_hits == 1 && dev.staging_owner_hits == 1);

    // 2nd staged slab (40 MiB doesn't fit in 1st slab's remaining 24 MiB -> new 64 MiB slab -> 256 MiB reserved).
    CHECK(pool.allocate(dev, 40ull << 20, off2, m2, false, kCap, &at_cap));
    CHECK(!at_cap);
    CHECK(pool.reserved() == (256ull << 20));
    CHECK(dev.vram_owner_hits == 2 && dev.staging_owner_hits == 2);

    // 3rd allocation exceeds the 256 MiB cap (both VRAM + host mirror accounted for) -> refused with at_cap.
    CHECK(!pool.allocate(dev, 40ull << 20, off3, m3, false, kCap, &at_cap));
    CHECK(at_cap);

    // Freeing off1 leaves 1 empty 64 MiB spare (kept -> 256 MiB reserved); freeing off2 makes 2 empty slabs, so the
    // 2nd is destroyed, leaving 1 spare (128 MiB reserved, 2 buffers + 2 memories live).
    CHECK(pool.free(dev, off1, 40ull << 20));
    CHECK(pool.reserved() == (256ull << 20));
    CHECK(pool.free(dev, off2, 40ull << 20));
    CHECK(pool.reserved() == (128ull << 20));
    CHECK(dev.ctx.vk.live_buffers == 2 && dev.ctx.vk.live_memories == 2);

    pool.release(dev);
    CHECK(pool.reserved() == 0);
    CHECK(dev.ctx.vk.live_buffers == 0 && dev.ctx.vk.live_memories == 0);

    // Staging map failure injection: b.buffer must stay unbound until staging bind+map succeed, so host fallback
    // binds b.buffer exactly once (never a duplicate vkBindBufferMemory).
    rt::d3d12::TitleBufferWindows fallback_pool;
    fallback_pool.set_staged(true);
    dev.ctx.vk.fail_next_map = true;
    VkDeviceSize off_fb = 0;
    std::uint8_t* m_fb = nullptr;
    CHECK(fallback_pool.allocate(dev, 4ull << 20, off_fb, m_fb, false, kCap, &at_cap));
    CHECK(m_fb != nullptr);
    for (const std::size_t binds : dev.ctx.vk.buf_binds) CHECK(binds <= 1);
    fallback_pool.release(dev);
    CHECK(dev.ctx.vk.live_buffers == 0 && dev.ctx.vk.live_memories == 0);
    return 0;
}

const std::uint8_t* ptr_offset(const std::uint8_t* p, std::size_t off) {
    return reinterpret_cast<const std::uint8_t*>(reinterpret_cast<std::uintptr_t>(p) + off);
}

struct WindowLifecycleMockVk {
    struct CopyRecord {
        VkBuffer src{};
        VkBuffer dst{};
        std::vector<VkBufferCopy> regions;
    };
    struct BufferBatch {
        VkBuffer src{};
        VkBuffer dst{};
        std::vector<VkBufferCopy> regions;
    };
    std::vector<VkDeviceSize> buf_sizes;
    std::vector<std::uintptr_t> mem_hosts;
    mutable std::vector<CopyRecord> copies;
    std::size_t live_buffers = 0;
    std::size_t live_memories = 0;
    std::uintptr_t next_host_base = 0x10000000000ull;

    VkResult vkCreateBuffer(VkDevice, const VkBufferCreateInfo* info, const VkAllocationCallbacks*, VkBuffer* out) {
        buf_sizes.push_back(info->size);
        *out = reinterpret_cast<VkBuffer>(static_cast<std::uintptr_t>(buf_sizes.size()));
        ++live_buffers;
        return VK_SUCCESS;
    }
    void vkDestroyBuffer(VkDevice, VkBuffer b, const VkAllocationCallbacks*) {
        if (b && live_buffers) --live_buffers;
    }
    void vkGetBufferMemoryRequirements(VkDevice, VkBuffer b, VkMemoryRequirements* req) {
        const auto idx = reinterpret_cast<std::uintptr_t>(b) - 1;
        req->size = buf_sizes[idx];
        req->alignment = 64;
        req->memoryTypeBits = 0x3u;
    }
    VkResult vkBindBufferMemory(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) { return VK_SUCCESS; }
    VkResult vkMapMemory(VkDevice, VkDeviceMemory m, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void** out) {
        const auto idx = reinterpret_cast<std::uintptr_t>(m) - 1;
        *out = reinterpret_cast<void*>(mem_hosts[idx]);
        return VK_SUCCESS;
    }
    void vkUnmapMemory(VkDevice, VkDeviceMemory) {}
    void vkFreeMemory(VkDevice, VkDeviceMemory m, const VkAllocationCallbacks*) {
        if (m && live_memories) --live_memories;
    }
    void vkCmdCopyBuffer(VkCommandBuffer, VkBuffer src, VkBuffer dst, std::uint32_t count,
                         const VkBufferCopy* regions) const {
        copies.push_back({src, dst, std::vector<VkBufferCopy>(regions, regions + count)});
    }
    static VkDeviceAddress get_bda(VkDevice, const VkBufferDeviceAddressInfo* info) {
        const auto idx = reinterpret_cast<std::uintptr_t>(info->buffer);
        return 0x100000000ull + idx * (128ull << 20);
    }
    VkDeviceAddress (*vkGetBufferDeviceAddress)(VkDevice, const VkBufferDeviceAddressInfo*) = &get_bda;
};

struct WindowLifecycleMockDevice {
    struct Context {
        WindowLifecycleMockVk vk;
    } ctx;
    Context* context = &ctx;
    struct {
        VkDevice device = nullptr;
    } info;
    struct {
        VkDeviceAddress address = 0x100000000ull;
    } arena;
    VkPhysicalDeviceMemoryProperties memory{};
    bool host_cached = true;

    explicit WindowLifecycleMockDevice(bool cached_host = true) : host_cached(cached_host) {
        memory.memoryTypeCount = 2;
        memory.memoryHeapCount = 2;
        memory.memoryHeaps[0] = {24ull << 30, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
        memory.memoryHeaps[1] = {64ull << 30, 0};
        memory.memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
        memory.memoryTypes[1] = {
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                (cached_host ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0u),
            1};
    }
    void share(VkBufferCreateInfo&) const {}
    bool vsharp_offsets_signed() const { return false; }
    VkDeviceMemory allocate(const VkMemoryRequirements& req, VkMemoryPropertyFlags required, VkMemoryPropertyFlags,
                            VkMemoryPropertyFlags* chosen, bool) {
        if (required & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
            if (chosen) *chosen = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            ctx.vk.mem_hosts.push_back(0);
        } else {
            if (chosen)
                *chosen = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                          (host_cached ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0u);
            const std::uintptr_t stride = std::max<std::uintptr_t>(256ull << 20, static_cast<std::uintptr_t>(req.size));
            const std::uintptr_t base = ctx.vk.next_host_base;
            ctx.vk.next_host_base += stride;
            ctx.vk.mem_hosts.push_back(base);
        }
        ++ctx.vk.live_memories;
        return reinterpret_cast<VkDeviceMemory>(static_cast<std::uintptr_t>(ctx.vk.mem_hosts.size()));
    }
};

// Destroying a staged block must unpublish it (so commit_uploads, note_host_readbacks, collect_host_readbacks, and
// staging_stats never touch a freed StagedSlot) while keeping cumulative staging stats accurate.
int test_staged_destroy_unpublishes_and_preserves_stats() {
    WindowLifecycleMockDevice dev(true);
    rt::d3d12::TitleBufferWindows pool;
    pool.set_staged(true);

    VkDeviceSize off1 = 0, off2 = 0, off3 = 0;
    std::uint8_t *m1 = nullptr, *m2 = nullptr, *m3 = nullptr;
    VkBuffer buf1 = VK_NULL_HANDLE, buf2 = VK_NULL_HANDLE, buf3 = VK_NULL_HANDLE;
    CHECK(pool.allocate(dev, 40 * MiB, off1, m1, false, UINT64_MAX, nullptr, &buf1));
    CHECK(pool.allocate(dev, 40 * MiB, off2, m2, false, UINT64_MAX, nullptr, &buf2));
    // Oversized (> 64 MiB kStagedBlockSize) so freeing off3 immediately destroys its block instead of keeping a spare.
    CHECK(pool.allocate(dev, 70 * MiB, off3, m3, false, UINT64_MAX, nullptr, &buf3));
    CHECK(pool.block_count() == 3);

    CHECK(pool.mark_dirty_ptr(m1, 128));
    CHECK(pool.mark_dirty_ptr(ptr_offset(m2, 64), 256));
    CHECK(pool.mark_dirty_ptr(ptr_offset(m3, 128), 512));

    std::size_t slot2 = 0, slot3 = 0;
    VkBufferCopy reg2{}, reg3{};
    CHECK(pool.find_staged_range(ptr_offset(m2, 64), 256, slot2, reg2));
    CHECK(pool.find_staged_range(ptr_offset(m3, 128), 512, slot3, reg3));
    CHECK(slot2 != slot3);

    CHECK(pool.record_uploads(VK_NULL_HANDLE, dev.ctx.vk));
    CHECK(dev.ctx.vk.copies.size() == 3);
    dev.ctx.vk.copies.clear();

    // Destroy block 3 while its last_upload is still pending, then simulate a failed submit (commit_uploads(false)).
    CHECK(pool.free(dev, off3, 70 * MiB));
    CHECK(pool.block_count() == 2);
    pool.commit_uploads(false);

    // Only the two surviving blocks should be requeued; destroyed block 3 must not be touched or copied.
    CHECK(pool.record_uploads(VK_NULL_HANDLE, dev.ctx.vk));
    CHECK(dev.ctx.vk.copies.size() == 2);
    for (const auto& c : dev.ctx.vk.copies) CHECK(c.dst != buf3);
    pool.commit_uploads(true);
    dev.ctx.vk.copies.clear();

    // Destroyed block 3 must no longer be discoverable by any reader.
    VkBuffer found_buf = VK_NULL_HANDLE;
    VkDeviceSize found_off = 0;
    CHECK(!pool.find_mapped(m3, 64, found_buf, found_off));
    CHECK(!pool.mark_dirty_ptr(m3, 64));
    std::size_t stale_slot = 0;
    VkBufferCopy stale_reg{};
    CHECK(!pool.find_staged_range(m3, 64, stale_slot, stale_reg));
    std::size_t live_published = 0;
    pool.for_each_block([&](VkDeviceAddress, VkDeviceSize) { ++live_published; });
    CHECK(live_published == 2);

    // Stale slot3 must be ignored by both collect_host_readbacks and note_host_readbacks (no UAF, no stats mutation).
    std::map<std::size_t, std::vector<VkBufferCopy>> stale_map{{slot3, {reg3}}};
    std::vector<WindowLifecycleMockVk::BufferBatch> batches;
    std::vector<std::size_t> rb_slots;
    pool.collect_host_readbacks(stale_map, batches, rb_slots);
    CHECK(batches.empty() && rb_slots.empty());
    pool.note_host_readbacks({slot3}, stale_map);

    // Cumulative staging_stats must preserve block 3's flush and report 0 readbacks.
    const auto st1 = pool.staging_stats();
    CHECK(st1.flushes == 5);
    CHECK(st1.regions == 5);
    CHECK(st1.bytes == 128 + 256 + 512 + 128 + 256);
    CHECK(st1.readbacks == 0);
    CHECK(st1.readback_regions == 0);
    CHECK(st1.readback_bytes == 0);

    // Record a readback on block 2, then free block 1 (kept as spare) and block 2 (destroyed as 2nd empty slab).
    std::map<std::size_t, std::vector<VkBufferCopy>> live_map{{slot2, {reg2}}};
    pool.collect_host_readbacks(live_map, batches, rb_slots);
    CHECK(batches.size() == 1 && rb_slots.size() == 1 && rb_slots[0] == slot2);
    pool.note_host_readbacks(rb_slots, live_map);

    CHECK(pool.free(dev, off1, 40 * MiB));
    CHECK(pool.free(dev, off2, 40 * MiB));
    CHECK(pool.block_count() == 1);
    pool.commit_uploads(true);
    pool.note_host_readbacks({slot2}, live_map);

    const auto st2 = pool.staging_stats();
    CHECK(st2.flushes == 5);
    CHECK(st2.readbacks == 1);
    CHECK(st2.readback_regions == 1);
    CHECK(st2.readback_bytes == 256);

    pool.release(dev);
    const auto st3 = pool.staging_stats();
    CHECK(st3.flushes == 0 && st3.readbacks == 0 && st3.bytes == 0);
    CHECK(dev.ctx.vk.live_buffers == 0 && dev.ctx.vk.live_memories == 0);
    return 0;
}

// Creating and destroying more than 4096 blocks must keep publishing new blocks (no non-reusable kPublished ceiling).
int test_published_slot_reuse_past_4096_blocks() {
    constexpr std::size_t kChurn = 4200;

    // 1. Unstaged uncached blocks (keep 2 pinned standard blocks so block_count toggles 2<->3 while 5 MiB > 4 MiB
    //    oversized blocks are destroyed on every free, avoiding power-of-two log spam).
    {
        WindowLifecycleMockDevice dev(/*cached_host=*/false);
        rt::d3d12::TitleBufferWindows pool;
        VkDeviceSize p1 = 0, p2 = 0;
        std::uint8_t *pm1 = nullptr, *pm2 = nullptr;
        CHECK(pool.allocate(dev, 4 * MiB, p1, pm1));
        CHECK(pool.allocate(dev, 4 * MiB, p2, pm2));
        for (std::size_t i = 0; i < kChurn; ++i) {
            VkDeviceSize off = 0;
            std::uint8_t* m = nullptr;
            CHECK(pool.allocate(dev, 5 * MiB, off, m));
            CHECK(pool.free(dev, off, 5 * MiB));
        }
        CHECK(pool.block_count() == 2);

        VkDeviceSize off = 0, buf_off = 0;
        std::uint8_t* m = nullptr;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceAddress bda = 0;
        CHECK(pool.allocate(dev, 5 * MiB, off, m, false, UINT64_MAX, nullptr, &buf, &buf_off, &bda));
        CHECK(buf_off == 0);

        std::size_t visited = 0;
        bool saw_new = false;
        pool.for_each_block([&](VkDeviceAddress a, VkDeviceSize cap) {
            ++visited;
            if (a == bda && cap == 5 * MiB) saw_new = true;
        });
        CHECK(visited == 3 && saw_new);

        VkBuffer found_buf = VK_NULL_HANDLE;
        VkDeviceSize found_off = 0;
        CHECK(pool.find_mapped(ptr_offset(m, 128), 256, found_buf, found_off));
        CHECK(found_buf == buf && found_off == 128);

        found_buf = VK_NULL_HANDLE;
        found_off = 0;
        CHECK(pool.find_uncached_buffer(ptr_offset(m, 256), 512, found_buf, found_off));
        CHECK(found_buf == buf && found_off == 256);

        pool.release(dev);
        CHECK(dev.ctx.vk.live_buffers == 0 && dev.ctx.vk.live_memories == 0);
    }

    // 2. Staged blocks (2 pinned 64 MiB slabs + 4200 oversized 65 MiB slabs destroyed on every free).
    {
        WindowLifecycleMockDevice dev(/*cached_host=*/true);
        rt::d3d12::TitleBufferWindows pool;
        pool.set_staged(true);
        VkDeviceSize p1 = 0, p2 = 0;
        std::uint8_t *pm1 = nullptr, *pm2 = nullptr;
        CHECK(pool.allocate(dev, 40 * MiB, p1, pm1));
        CHECK(pool.allocate(dev, 40 * MiB, p2, pm2));
        std::size_t first_slot = 0;
        for (std::size_t i = 0; i < kChurn; ++i) {
            VkDeviceSize off = 0;
            std::uint8_t* m = nullptr;
            CHECK(pool.allocate(dev, 65 * MiB, off, m));
            if (i == 0) {
                VkBufferCopy r{};
                CHECK(pool.find_staged_range(m, 64, first_slot, r));
            }
            CHECK(pool.free(dev, off, 65 * MiB));
        }
        CHECK(pool.block_count() == 2);

        VkDeviceSize off = 0, buf_off = 0;
        std::uint8_t* m = nullptr;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceAddress bda = 0;
        CHECK(pool.allocate(dev, 65 * MiB, off, m, false, UINT64_MAX, nullptr, &buf, &buf_off, &bda));
        CHECK(buf_off == 0);

        std::size_t visited = 0;
        bool saw_new = false;
        pool.for_each_block([&](VkDeviceAddress a, VkDeviceSize cap) {
            ++visited;
            if (a == bda && cap == 65 * MiB) saw_new = true;
        });
        CHECK(visited == 3 && saw_new);

        VkBuffer found_buf = VK_NULL_HANDLE;
        VkDeviceSize found_off = 0;
        CHECK(pool.find_mapped(ptr_offset(m, 64), 128, found_buf, found_off));
        CHECK(found_buf == buf && found_off == 64);

        CHECK(pool.mark_dirty_ptr(ptr_offset(m, 64), 128));
        std::size_t slot_new = 0;
        VkBufferCopy region{};
        CHECK(pool.find_staged_range(ptr_offset(m, 64), 128, slot_new, region));
        CHECK(slot_new != first_slot);
        CHECK(region.srcOffset == 64 && region.dstOffset == 64 && region.size == 128);

        CHECK(pool.record_uploads(VK_NULL_HANDLE, dev.ctx.vk));
        CHECK(dev.ctx.vk.copies.size() == 1 && dev.ctx.vk.copies[0].dst == buf);
        pool.commit_uploads(true);

        // Stale first_slot must not collide with slot_new; slot_new must collect and note its readback cleanly.
        std::map<std::size_t, std::vector<VkBufferCopy>> per_slot{{first_slot, {region}}, {slot_new, {region}}};
        std::vector<WindowLifecycleMockVk::BufferBatch> batches;
        std::vector<std::size_t> rb_slots;
        pool.collect_host_readbacks(per_slot, batches, rb_slots);
        CHECK(batches.size() == 1 && rb_slots.size() == 1 && rb_slots[0] == slot_new);
        pool.note_host_readbacks(rb_slots, per_slot);

        const auto st = pool.staging_stats();
        CHECK(st.flushes == 1 && st.bytes == 128 && st.readbacks == 1 && st.readback_bytes == 128);

        pool.release(dev);
        CHECK(dev.ctx.vk.live_buffers == 0 && dev.ctx.vk.live_memories == 0);
    }
    return 0;
}

// Concurrent readers, uploader (record_uploads/commit_uploads), and readback collector
// (find_staged_range/collect_host_readbacks/note_host_readbacks) must remain race-free while staged blocks are
// allocated and destroyed on another thread.
int test_concurrent_readers_during_destroy_and_reuse() {
    WindowLifecycleMockDevice dev(/*cached_host=*/true);
    rt::d3d12::TitleBufferWindows pool;
    pool.set_staged(true);

    VkDeviceSize pinned_off = 0, pinned_off2 = 0;
    std::uint8_t *pinned_mapped = nullptr, *pinned_mapped2 = nullptr;
    VkBuffer pinned_buf = VK_NULL_HANDLE;
    VkDeviceAddress pinned_bda = 0;
    CHECK(pool.allocate(dev, 40 * MiB, pinned_off, pinned_mapped, false, UINT64_MAX, nullptr, &pinned_buf, nullptr,
                        &pinned_bda));
    CHECK(pool.allocate(dev, 40 * MiB, pinned_off2, pinned_mapped2));

    std::size_t pinned_slot = 0;
    VkBufferCopy pinned_region{};
    CHECK(pool.find_staged_range(ptr_offset(pinned_mapped, 16), 32, pinned_slot, pinned_region));

    std::atomic<bool> stop{false};
    std::atomic<bool> failed{false};
    std::atomic<std::size_t> stale_slot{0};

    auto reader_fn = [&] {
        std::uint64_t last_flushes = 0;
        std::uint64_t last_readbacks = 0;
        while (!stop.load(std::memory_order_acquire)) {
            bool saw_pinned = false;
            pool.for_each_block([&](VkDeviceAddress addr, VkDeviceSize) {
                if (addr == pinned_bda) saw_pinned = true;
            });
            if (!saw_pinned) failed.store(true, std::memory_order_relaxed);

            VkBuffer b = VK_NULL_HANDLE;
            VkDeviceSize o = 0;
            if (!pool.find_mapped(ptr_offset(pinned_mapped, 16), 32, b, o) || b != pinned_buf || o != 16)
                failed.store(true, std::memory_order_relaxed);

            std::size_t slot = 0;
            VkBufferCopy region{};
            if (!pool.find_staged_range(ptr_offset(pinned_mapped, 16), 32, slot, region) || slot != pinned_slot)
                failed.store(true, std::memory_order_relaxed);

            if (!pool.mark_dirty_ptr(ptr_offset(pinned_mapped, 16), 32)) failed.store(true, std::memory_order_relaxed);

            const auto st = pool.staging_stats();
            if (st.flushes < last_flushes || st.readbacks < last_readbacks)
                failed.store(true, std::memory_order_relaxed);
            last_flushes = st.flushes;
            last_readbacks = st.readbacks;
        }
    };

    auto uploader_fn = [&] {
        WindowLifecycleMockVk local_vk;
        std::size_t round = 0;
        while (!stop.load(std::memory_order_acquire)) {
            if (pool.record_uploads(VK_NULL_HANDLE, local_vk)) {
                pool.commit_uploads((round++ & 1) == 0);
                local_vk.copies.clear();
            }
        }
    };

    auto readback_fn = [&] {
        while (!stop.load(std::memory_order_acquire)) {
            std::map<std::size_t, std::vector<VkBufferCopy>> per_slot{
                {pinned_slot, {{64, 64, 32}}},
            };
            if (const std::size_t s = stale_slot.load(std::memory_order_acquire))
                per_slot[s].push_back({0, 0, 64});
            std::vector<WindowLifecycleMockVk::BufferBatch> batches;
            std::vector<std::size_t> rb_slots;
            pool.collect_host_readbacks(per_slot, batches, rb_slots);
            if (!rb_slots.empty()) pool.note_host_readbacks(rb_slots, per_slot);
            if (const std::size_t s = stale_slot.load(std::memory_order_acquire)) {
                const std::map<std::size_t, std::vector<VkBufferCopy>> stale_only{{s, {{0, 0, 64}}}};
                pool.note_host_readbacks({s}, stale_only);
            }
        }
    };

    std::thread r1(reader_fn);
    std::thread uploader(uploader_fn);
    std::thread readbacker(readback_fn);

    for (std::size_t i = 0; i < 200; ++i) {
        VkDeviceSize off = 0;
        std::uint8_t* m = nullptr;
        if (!pool.allocate(dev, 65 * MiB, off, m)) {
            failed.store(true, std::memory_order_relaxed);
            break;
        }
        std::size_t slot = 0;
        VkBufferCopy r{};
        if (!pool.find_staged_range(m, 64, slot, r) || !pool.mark_dirty_ptr(m, 64)) {
            failed.store(true, std::memory_order_relaxed);
        }
        if (!pool.free(dev, off, 65 * MiB)) {
            failed.store(true, std::memory_order_relaxed);
            break;
        }
        stale_slot.store(slot, std::memory_order_release);
    }

    stop.store(true, std::memory_order_release);
    r1.join();
    uploader.join();
    readbacker.join();

    // Flush any final dirty mark on the pinned slab so post-join stats are strictly positive even on fast loops.
    CHECK(pool.mark_dirty_ptr(ptr_offset(pinned_mapped, 16), 32));
    CHECK(pool.record_uploads(VK_NULL_HANDLE, dev.ctx.vk));
    pool.commit_uploads(true);
    dev.ctx.vk.copies.clear();

    CHECK(!failed.load(std::memory_order_acquire));
    CHECK(pool.staging_stats().flushes >= 1);
    pool.release(dev);
    CHECK(dev.ctx.vk.live_buffers == 0 && dev.ctx.vk.live_memories == 0);
    return 0;
}

}  // namespace

int main() {
    if (test_mode_parsing()) return 1;
    if (test_decision_policy()) return 1;
    if (test_exact_byte_dirty_coalescing()) return 1;
    if (test_mapped_ranges_and_readback_subtract()) return 1;
    if (test_compaction_under_many_small_marks()) return 1;
    if (test_staged_slab_budget_and_reclamation()) return 1;
    if (test_staged_destroy_unpublishes_and_preserves_stats()) return 1;
    if (test_published_slot_reuse_past_4096_blocks()) return 1;
    if (test_concurrent_readers_during_destroy_and_reuse()) return 1;
    std::printf("arena_staging_test: OK\n");
    return 0;
}
