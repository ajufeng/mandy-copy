#pragma once

// Staged DEVICE_LOCAL GPU address arena (RT-ARENA-DEVICE-LOCAL-STAGED):
//
// On GPUs without Resizable BAR (where the DEVICE_LOCAL | HOST_VISIBLE BAR1 heap is <= 256 MiB), a host-visible
// 4 GiB GPU address arena cannot fit in BAR1 and falls back to HOST_VISIBLE system RAM over PCIe (~15-25 GB/s
// instead of GDDR VRAM bandwidth). Putting `arena.buffer` in DEVICE_LOCAL-only VRAM and pairing it with a
// HOST_VISIBLE | HOST_COHERENT staging buffer keeps shader reads in VRAM while CPU writers (ShadowPages, console
// descriptor heaps, shader uploads, write_arena_value, placed buffers) continue writing to `arena.mapped`.
//
// Dirty writes are tracked at exact byte granularity (not rounded up to 4 KiB pages) so flushing a 256-byte
// ShadowPages piece, a 32-byte descriptor slot, or an 8-byte list value never clobbers a neighboring GPU write
// on the same page.
//
// Controlled by LEONIDA_DEVICE_LOCAL_ARENA:
//   - unset / "auto" : enabled automatically when the arena cannot fit in DEVICE_LOCAL | HOST_VISIBLE memory
//                      and a DEVICE_LOCAL memory type plus a HOST_VISIBLE staging type both fit;
//   - "1" / "on"     : forced on whenever DEVICE_LOCAL + HOST_VISIBLE types fit (for testing on ReBAR / iGPUs);
//   - "0" / "off"    : disabled (keep the single host-visible arena).
//
// Pure header depending only on Vulkan headers and the C++ standard library, so it builds and tests natively on
// Linux, macOS, and Windows (arena_staging_test).

#include "arena_size.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace leonida {

enum class ArenaStagingMode { auto_mode, force, off };

inline ArenaStagingMode parse_arena_staging_mode(const char* env) {
    if (!env || !*env) return ArenaStagingMode::auto_mode;
    auto eq_ci = [](const char* a, const char* b) {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b)))
                return false;
            ++a;
            ++b;
        }
        return *a == 0 && *b == 0;
    };
    if (eq_ci(env, "0") || eq_ci(env, "off") || eq_ci(env, "false")) return ArenaStagingMode::off;
    if (eq_ci(env, "1") || eq_ci(env, "on") || eq_ci(env, "true")) return ArenaStagingMode::force;
    return ArenaStagingMode::auto_mode;
}

// LEONIDA_EXTERNAL_WINDOWS_MB: an optional budget, in MiB, for the title-buffer windows made outside the arena
// (TitleBufferWindows; a staged block counts its VRAM slab and its host staging mirror). A whole number of MiB, with
// surrounding whitespace allowed (cmd's `set VAR=64 && ...` keeps the space), sets the budget. Unset, blank or 0: no
// budget, so a window is refused only when memory runs out. Anything else also gives no budget and sets `*rejected`, so
// the caller can say the value was ignored. A window refused at a budget leaves its title memory without a GPU copy and
// the draws reading it lose geometry: at world load on an RTX 3090, with a full 4094 MiB arena, the former defaults
// (2048 MiB unstaged, 4096 MiB staged) refused about 50 and 33 windows.
inline VkDeviceSize parse_external_windows_budget(const char* env, bool* rejected = nullptr) {
    if (rejected) *rejected = false;
    if (!env) return UINT64_MAX;
    while (std::isspace(static_cast<unsigned char>(*env))) ++env;
    if (*env == '\0') return UINT64_MAX;
    char* end = const_cast<char*>(env);
    const unsigned long long mb = std::isdigit(static_cast<unsigned char>(*env)) ? std::strtoull(env, &end, 10) : 0;
    while (end != env && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (end == env || *end != '\0' || mb > (UINT64_MAX >> 20)) {
        if (rejected) *rejected = true;
        return UINT64_MAX;
    }
    return mb ? VkDeviceSize(mb) << 20 : UINT64_MAX;
}

struct ArenaStagingDecision {
    bool use_staged = false;
    std::uint32_t device_memory_type = UINT32_MAX;
    std::uint32_t host_memory_type = UINT32_MAX;
};

// Picks whether the arena should use a DEVICE_LOCAL buffer + HOST_VISIBLE staging buffer, and which Vulkan memory
// types each buffer should use. `host_requirements` may differ from `device_requirements` (the staging buffer only
// needs TRANSFER_SRC | TRANSFER_DST).
inline ArenaStagingDecision decide_arena_staging(const char* env, const VkPhysicalDeviceMemoryProperties& memory,
                                                 const VkMemoryRequirements& device_requirements,
                                                 const VkMemoryRequirements& host_requirements) {
    ArenaStagingDecision out{};
    const ArenaStagingMode mode = parse_arena_staging_mode(env);
    if (mode == ArenaStagingMode::off) return out;
    if (mode == ArenaStagingMode::auto_mode && device_local_arena_fits(memory, device_requirements)) return out;

    auto dev_order = memory_type_order(memory, device_requirements.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, device_requirements.size);
    if (dev_order.empty()) return out;
    // Prefer pure DEVICE_LOCAL (not HOST_VISIBLE) so the arena lives in full VRAM, never in a 256 MiB BAR1 window.
    std::stable_partition(dev_order.begin(), dev_order.end(), [&](std::uint32_t t) {
        return (memory.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0;
    });
    if (mode == ArenaStagingMode::auto_mode &&
        (memory.memoryTypes[dev_order.front()].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0)
        return out;

    auto host_order = memory_type_order(memory, host_requirements.memoryTypeBits, kArenaRequiredMemory, 0,
                                        host_requirements.size);
    if (host_order.empty()) return out;
    // Keep the staging mirror out of DEVICE_LOCAL (do not consume BAR1 or VRAM for the host mirror).
    std::stable_partition(host_order.begin(), host_order.end(), [&](std::uint32_t t) {
        return (memory.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0;
    });

    out.use_staged = true;
    out.device_memory_type = dev_order.front();
    out.host_memory_type = host_order.front();
    return out;
}

inline ArenaStagingDecision decide_arena_staging(const char* env, const VkPhysicalDeviceMemoryProperties& memory,
                                                 const VkMemoryRequirements& requirements) {
    return decide_arena_staging(env, memory, requirements, requirements);
}

class ArenaStaging {
public:
    struct Span {
        VkDeviceSize begin = 0;
        VkDeviceSize end = 0;
    };

    struct Stats {
        std::uint64_t flushes = 0;
        std::uint64_t regions = 0;
        std::uint64_t bytes = 0;
        std::uint64_t readbacks = 0;
        std::uint64_t readback_regions = 0;
        std::uint64_t readback_bytes = 0;
    };

    void init(VkDeviceSize size) {
        std::lock_guard lock(mutex_);
        size_ = size;
        pending_.clear();
        mapped_.clear();
        compact_at_ = kCompactThreshold;
        stats_ = {};
        has_dirty_.store(false, std::memory_order_release);
        has_mapped_.store(false, std::memory_order_release);
    }

    void reset() { init(0); }

    bool active() const { return size_ != 0; }
    VkDeviceSize size() const { return size_; }

    // Records [offset, offset + bytes) as modified in the host staging buffer and needing upload to DEVICE_LOCAL VRAM.
    void mark(VkDeviceSize offset, VkDeviceSize bytes) {
        if (!bytes || offset >= size_) return;
        const VkDeviceSize end = offset + std::min(bytes, size_ - offset);
        if (end <= offset) return;
        std::lock_guard lock(mutex_);
        if (!pending_.empty()) {
            Span& back = pending_.back();
            if (offset <= back.end && end >= back.begin) {
                if (offset < back.begin) back.begin = offset;
                if (end > back.end) back.end = end;
                has_dirty_.store(true, std::memory_order_release);
                return;
            }
        }
        pending_.push_back({offset, end});
        if (pending_.size() >= compact_at_) {
            coalesce_locked(pending_);
            compact_at_ = std::max(kCompactThreshold, pending_.size() * 2);
        }
        has_dirty_.store(true, std::memory_order_release);
    }

    // Tracks a CPU-writable buffer range that the application keeps persistently Map()ed in the arena.
    void track_mapped(VkDeviceSize offset, VkDeviceSize bytes) {
        if (!bytes || offset >= size_) return;
        const VkDeviceSize end = offset + std::min(bytes, size_ - offset);
        if (end <= offset) return;
        std::lock_guard lock(mutex_);
        for (auto& m : mapped_) {
            if (m.begin == offset && m.end == end) {
                ++m.refs;
                return;
            }
        }
        mapped_.push_back({offset, end, 1});
        has_mapped_.store(true, std::memory_order_release);
    }

    void untrack_mapped(VkDeviceSize offset, VkDeviceSize bytes) {
        if (!bytes || offset >= size_) return;
        const VkDeviceSize end = offset + std::min(bytes, size_ - offset);
        std::lock_guard lock(mutex_);
        for (auto it = mapped_.begin(); it != mapped_.end(); ++it) {
            if (it->begin == offset && it->end == end) {
                if (--it->refs == 0) mapped_.erase(it);
                break;
            }
        }
        has_mapped_.store(!mapped_.empty(), std::memory_order_release);
    }

    // Drains all dirty ranges (plus any actively mapped writable ranges) into coalesced VkBufferCopy regions.
    bool drain(std::vector<VkBufferCopy>& out) {
        out.clear();
        if (!has_dirty_.load(std::memory_order_acquire) && !has_mapped_.load(std::memory_order_acquire)) return false;
        std::vector<Span> local;
        {
            std::lock_guard lock(mutex_);
            local.swap(pending_);
            compact_at_ = kCompactThreshold;
            has_dirty_.store(false, std::memory_order_release);
            for (const auto& m : mapped_) local.push_back({m.begin, m.end});
        }
        if (local.empty()) return false;
        coalesce_locked(local);
        out.reserve(local.size());
        std::uint64_t total_bytes = 0;
        for (const Span& s : local) {
            if (s.end <= s.begin) continue;
            const VkDeviceSize len = s.end - s.begin;
            out.push_back({s.begin, s.begin, len});
            total_bytes += len;
        }
        if (out.empty()) return false;
        {
            std::lock_guard lock(mutex_);
            ++stats_.flushes;
            stats_.regions += out.size();
            stats_.bytes += total_bytes;
        }
        return true;
    }

    // Restores previously drained copies if vkQueueSubmit failed before reaching the GPU.
    void requeue(const std::vector<VkBufferCopy>& copies) {
        if (copies.empty()) return;
        std::lock_guard lock(mutex_);
        pending_.reserve(pending_.size() + copies.size());
        for (const VkBufferCopy& c : copies) {
            if (!c.size || c.srcOffset >= size_) continue;
            const VkDeviceSize end = c.srcOffset + std::min(c.size, size_ - c.srcOffset);
            if (end > c.srcOffset) pending_.push_back({c.srcOffset, end});
        }
        if (!pending_.empty()) {
            coalesce_locked(pending_);
            compact_at_ = std::max(kCompactThreshold, pending_.size() * 2);
            has_dirty_.store(true, std::memory_order_release);
        }
    }

    // Removes any sub-ranges currently marked dirty (or actively mapped writable) from `readback` so a GPU->host
    // readback copy never overwrites unflushed CPU writes in the host staging buffer. Coalesces `readback` as well.
    void subtract_dirty(std::vector<VkBufferCopy>& readback) const {
        if (readback.empty()) return;
        std::vector<Span> req;
        req.reserve(readback.size());
        for (const VkBufferCopy& c : readback) {
            if (!c.size || c.srcOffset >= size_) continue;
            const VkDeviceSize end = c.srcOffset + std::min(c.size, size_ - c.srcOffset);
            if (end > c.srcOffset) req.push_back({c.srcOffset, end});
        }
        coalesce_locked(req);

        std::vector<Span> dirty;
        if (has_dirty_.load(std::memory_order_acquire) || has_mapped_.load(std::memory_order_acquire)) {
            std::lock_guard lock(mutex_);
            dirty = pending_;
            for (const auto& m : mapped_) dirty.push_back({m.begin, m.end});
        }
        coalesce_locked(dirty);

        readback.clear();
        std::size_t d = 0;
        for (const Span& r : req) {
            VkDeviceSize cur = r.begin;
            while (d < dirty.size() && dirty[d].end <= cur) ++d;
            for (std::size_t k = d; k < dirty.size() && dirty[k].begin < r.end; ++k) {
                if (dirty[k].begin > cur) readback.push_back({cur, cur, dirty[k].begin - cur});
                cur = std::max(cur, dirty[k].end);
                if (cur >= r.end) break;
            }
            if (cur < r.end) readback.push_back({cur, cur, r.end - cur});
        }
    }

    void note_readback(const std::vector<VkBufferCopy>& copies) {
        if (copies.empty()) return;
        std::uint64_t bytes = 0;
        for (const VkBufferCopy& c : copies) bytes += c.size;
        std::lock_guard lock(mutex_);
        ++stats_.readbacks;
        stats_.readback_regions += copies.size();
        stats_.readback_bytes += bytes;
    }

    Stats stats() const {
        std::lock_guard lock(mutex_);
        return stats_;
    }

private:
    struct MappedRange {
        VkDeviceSize begin = 0;
        VkDeviceSize end = 0;
        std::uint32_t refs = 0;
    };

    static constexpr std::size_t kCompactThreshold = 4096;

    static void coalesce_locked(std::vector<Span>& spans) {
        if (spans.size() <= 1) return;
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
            return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
        });
        std::size_t out = 0;
        for (std::size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].begin <= spans[out].end) {
                if (spans[i].end > spans[out].end) spans[out].end = spans[i].end;
            } else {
                spans[++out] = spans[i];
            }
        }
        spans.resize(out + 1);
    }

    VkDeviceSize size_ = 0;
    mutable std::mutex mutex_;
    std::vector<Span> pending_;
    std::vector<MappedRange> mapped_;
    std::size_t compact_at_ = kCompactThreshold;
    std::atomic<bool> has_dirty_{false};
    std::atomic<bool> has_mapped_{false};
    Stats stats_{};
};

}  // namespace leonida
