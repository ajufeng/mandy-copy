#pragma once
// Console command-list memory writes and waits (docs/d3d12_xs_console_abi.md §5.5): the runtime half of list slots
// 71-74 (newer layout; 69-72 in the older one). Included by d3d12_xs_device.cpp only; the list and queue proxies
// there record and submit, this header keeps what has to outlive a call: the writes and waits in flight and the
// threads that settle them.
//
// What the console does. `WriteValueBottomOfPipeX`-style writes store 32 or 64 bits into title memory once the GPU
// work recorded before them has finished; a wait stops the queue's command processor until the 32 or 64 bits at an
// address compare true against a reference. The title chains jobs across its queues this way: a compute list waits
// at its start for a value a direct list writes as its first calls, and a direct list waits for values compute lists
// write near their end (measured on the retail title at the story load: `wait64(address, >=, tag)` on addresses
// other lists `write64(address, tag)`).
//
// What this runtime does. Neither has a D3D12 or Vulkan command. The proxy records them per list part (a list is
// cut at a wait recorded after work, d3d12_xs_device.cpp "list cut"), and the queue proxy submits part by part
// (writes recorded before a part's first wait land before it):
// - A part's writes land after the part has run: the queue proxy signals the queue's `written` fence behind the
//   lists of a group and the pump, a thread of its own, stores the values with the CPU once that fence is reached
//   (kernel_writes::store: one locked access for an aligned value, as any host write into title memory, so the
//   slot-133 shadows see it; an arena offset and a page xmem keeps PAGE_NOACCESS land through src/value_write_sink.h,
//   see land()). Later than the console, never earlier: a write in the middle of a part lands when the
//   whole part is done. Writes land in the order they were submitted, across queues too: the fences are read newest
//   first, so a write whose work waited for an older one (a relay, a title fence) is never seen done before it.
//   A timestamp write (write64 flags 1 and 2) lands the GPU's timestamp for its place in the list (Timestamps).
// - A wait that is met when its part is submitted costs nothing. One that a write still in flight will meet is
//   turned into a GPU wait on that write's fence (relay: the queue waits on the writer's `written` value, so the
//   GPU orders the two queues without a CPU round trip). Any other wait makes the queue wait on its `gate` fence,
//   which is signalled from the CPU once the memory compares true. The Vulkan layer holds a queue's later work,
//   Signals included, behind an unsatisfied fence wait without blocking the caller (src/queue_holds.h), so the
//   submitting thread never waits here, and the other queues' work, which does not wait for the gate, goes on.
// - The thread that signals a gate runs the work the layer held behind it (QueueHolds: the held lists' submission,
//   the shadow refresh, a deferred Present). That is the releaser, a second thread: the pump only decides, so
//   writes keep landing and other gates keep being looked at while held work runs.
// A gate is held until its value is in memory, with no timeout: the console's queue would stand there as long, and
// the work behind it reads what the writer produces. It goes without its value only when nothing else can make
// progress (src/list_value_progress.h: its writer is held behind a wait on its own queue, a cycle; a present is queued
// behind it; the title made no queue call while nothing ran), when the device is lost, and not at all once the
// process ends (stop()). Each such release is logged with the gate, the wait and the reason, and a wait released that
// way is watched for a while: met later, it is counted and logged with how much later.
// LEONIDA_LIST_VALUES=0 drops both methods (the behaviour before this file).

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <utility>
#include <vector>

#include "d3d12_xs_device.h"          // console_value_met, ListValueStats
#include "../src/list_value_progress.h"  // leonida::list_value_progress: which held gate may go without its value
#include "../src/queue_holds.h"       // leonida::queue_holds::any_progress: async/active/GPU queue work
#include "../src/title_page_watch.h"  // leonida::kernel_writes::store
#include "../src/value_write_sink.h"  // leonida::value_sink: the arena and xmem's PAGE_NOACCESS pages
#include "../src/submit_phases.h"     // the pump's and releaser's time in the "submit frame" line
#ifdef LEONIDA_VULKAN_DEVICE
#include "d3d12_com.h"  // rt::d3d12::fence_signal_submitted, queue_is_held, fence_signal_gpu_relay, fence_relay_wait
#endif

namespace rt::d3d12_xs::list_values {

// Whether a Signal of `value` on `fence` reached the GPU (else the layer holds it behind a wait: that work is not
// running). Without the Vulkan layer (the mock tests) every Signal goes through, unless a test says otherwise.
inline bool (*&signal_submitted_hook())(ID3D12Fence*, std::uint64_t) {
    static bool (*hook)(ID3D12Fence*, std::uint64_t) = nullptr;
    return hook;
}
inline bool signal_submitted(ID3D12Fence* fence, std::uint64_t value) {
    if (auto* hook = signal_submitted_hook()) return hook(fence, value);
#ifdef LEONIDA_VULKAN_DEVICE
    return rt::d3d12::fence_signal_submitted(fence, value);
#else
    (void)fence, (void)value;
    return true;
#endif
}

// Whether `queue` is genuinely blocked behind an unsatisfied fence wait in the layer (as opposed to an unheld Signal
// sitting in an async worker inbox). Without the Vulkan layer, falls back to `!signal_submitted_hook()` when a mock
// test installs one.
inline bool queue_is_held(ID3D12CommandQueue* queue, ID3D12Fence* written, std::uint64_t point) {
    if (auto* hook = signal_submitted_hook()) return !hook(written, point);
#ifdef LEONIDA_VULKAN_DEVICE
    (void)written, (void)point;
    return rt::d3d12::queue_is_held(queue);
#else
    (void)queue, (void)written, (void)point;
    return false;
#endif
}

// GPU-met gate signal (vis_seq = 0): skips bumping visibility_seq_ strictly when every wait of a memory gate
// transitioned false -> true via Pump::land() in the same pass. Test hookable for mock tests.
inline HRESULT (*&signal_gpu_relay_hook())(ID3D12Fence*, std::uint64_t) {
    static HRESULT (*hook)(ID3D12Fence*, std::uint64_t) = nullptr;
    return hook;
}
inline HRESULT signal_gate_fence(ID3D12Fence* fence, std::uint64_t value, bool gpu_relay) {
    if (gpu_relay) {
        if (auto* hook = signal_gpu_relay_hook()) return hook(fence, value);
#ifdef LEONIDA_VULKAN_DEVICE
        return rt::d3d12::fence_signal_gpu_relay(fence, value);
#endif
    }
    return fence->Signal(value);
}

// Retroactive GPU-to-GPU wait redirect (substituting a pending gate wait in QueueHolds onto writer->written fences,
// never GPU-signaling values->gate). Test hookable for mock tests.
struct RelayTarget {
    ID3D12Fence* fence = nullptr;
    std::uint64_t value = 0;
};
inline bool (*&relay_wait_hook())(ID3D12Fence*, std::uint64_t, std::span<const RelayTarget>) {
    static bool (*hook)(ID3D12Fence*, std::uint64_t, std::span<const RelayTarget>) = nullptr;
    return hook;
}
inline bool can_relay_wait() {
    if (relay_wait_hook()) return true;
#ifdef LEONIDA_VULKAN_DEVICE
    return true;
#else
    return false;
#endif
}
inline bool relay_gate_wait(ID3D12Fence* gate, std::uint64_t value, std::span<const RelayTarget> targets) {
    if (auto* hook = relay_wait_hook()) return hook(gate, value, targets);
#ifdef LEONIDA_VULKAN_DEVICE
    rt::d3d12::FenceRelayTarget inline_targets[8];
    std::vector<rt::d3d12::FenceRelayTarget> large;
    rt::d3d12::FenceRelayTarget* dst = inline_targets;
    if (targets.size() > 8) {
        large.resize(targets.size());
        dst = large.data();
    }
    for (std::size_t i = 0; i < targets.size(); ++i) dst[i] = {targets[i].fence, targets[i].value};
    return rt::d3d12::fence_relay_wait(gate, value, std::span<const rt::d3d12::FenceRelayTarget>(dst, targets.size()));
#else
    (void)gate, (void)value, (void)targets;
    return false;
#endif
}

struct Wait {
    std::uint64_t address;
    std::uint64_t reference;
    std::uint32_t comparison;
    bool wide;  // 64 bits; else the low 32 bits of memory and reference are compared
};

enum class WriteKind : std::uint8_t { value, gpu_timestamp, system_timestamp };

// The GPU timestamps of write64 flags 1 and 2: one timestamp query heap and one readback buffer per device, used as
// a ring of slots. A timestamp write takes a slot where the title records it: EndQuery(TIMESTAMP) on the real list
// (the Vulkan layer writes it at the bottom of the pipe, after the work recorded before it) and a ResolveQueryData of
// that one slot into the readback right after. The pump reads the slot once the part's fence has passed. The ticks
// are those of the queue's GetTimestampFrequency, which is what the queue proxy answers the title's frequency query
// with (newer layout slot 18).
class Timestamps {
public:
    static constexpr std::uint32_t kSlots = 4096;  // a few per frame: a slot comes back after hundreds of frames

    Timestamps(const Timestamps&) = delete;
    Timestamps& operator=(const Timestamps&) = delete;
    ~Timestamps() {
        if (readback_) {
            if (values_) readback_->Unmap(0, nullptr);
            readback_->Release();
        }
        if (heap_) heap_->Release();
    }

    // Null when the device cannot make the heap or the buffer: timestamps then come from the CPU clock at landing.
    static std::shared_ptr<Timestamps> create(ID3D12Device* device) {
        if (!device) return nullptr;
        auto stamps = std::shared_ptr<Timestamps>(new (std::nothrow) Timestamps);
        if (!stamps) return nullptr;
        D3D12_QUERY_HEAP_DESC heap{};
        heap.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        heap.Count = kSlots;
        if (FAILED(device->CreateQueryHeap(&heap, __uuidof(ID3D12QueryHeap),
                                           reinterpret_cast<void**>(&stamps->heap_))) ||
            !stamps->heap_)
            return nullptr;
        D3D12_HEAP_PROPERTIES readback{};
        readback.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC buffer{};
        buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        buffer.Width = kSlots * sizeof(std::uint64_t);
        buffer.Height = 1;
        buffer.DepthOrArraySize = 1;
        buffer.MipLevels = 1;
        buffer.SampleDesc.Count = 1;
        buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        void* mapped = nullptr;
        if (FAILED(device->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &buffer,
                                                   D3D12_RESOURCE_STATE_COPY_DEST, nullptr, __uuidof(ID3D12Resource),
                                                   reinterpret_cast<void**>(&stamps->readback_))) ||
            !stamps->readback_ || FAILED(stamps->readback_->Map(0, nullptr, &mapped)) || !mapped)
            return nullptr;
        stamps->values_ = static_cast<volatile std::uint64_t*>(mapped);
        return stamps;
    }

    // A slot for a timestamp recorded now, its readback value cleared (a slot the GPU has not written reads 0).
    std::uint32_t take() {
        const std::uint32_t slot = next_.fetch_add(1, std::memory_order_relaxed) % kSlots;
        values_[slot] = 0;
        return slot;
    }

    ID3D12QueryHeap* heap() const { return heap_; }
    ID3D12Resource* readback() const { return readback_; }
    std::uint64_t read(std::uint32_t slot) const { return slot < kSlots ? values_[slot] : 0; }

private:
    Timestamps() = default;
    ID3D12QueryHeap* heap_ = nullptr;
    ID3D12Resource* readback_ = nullptr;
    volatile std::uint64_t* values_ = nullptr;
    std::atomic<std::uint32_t> next_{0};
};

struct Write {
    std::uint64_t address;
    std::uint64_t value;
    std::uint8_t bytes;  // 4 or 8
    WriteKind kind;
    // A timestamp the GPU takes at the write's place in its list (null: the CPU clock at landing; a write that lands
    // before its part has run drops it, see ValueSubmission::part).
    std::shared_ptr<const Timestamps> stamps = nullptr;
    std::uint32_t slot = 0;
};

struct Counters {
    std::atomic<std::uint64_t> writes_recorded{0}, writes_landed{0}, writes_failed{0};
    std::atomic<std::uint64_t> waits_recorded{0}, waits_met_at_submit{0}, waits_relayed{0};
    // Gates held, met, and released without their value (all reasons; the ones below are part of it).
    std::atomic<std::uint64_t> gates_held{0}, gates_met{0}, gates_released{0};
    // Released because nothing else could run with a present queued behind them, because their writer was held behind
    // them (a cycle), because the title stopped calling while nothing ran, at device loss; released waits met later.
    std::atomic<std::uint64_t> released_present{0}, released_cycle{0}, released_stalled{0}, released_lost{0};
    std::atomic<std::uint64_t> met_after_release{0};
    std::atomic<std::uint64_t> cuts{0}, cuts_deferred{0}, cut_failures{0};
    // Writes and waits on bundles (not modelled: a bundle is never cut).
    std::atomic<std::uint64_t> bundle_ops{0};
    // The releaser's gate signals and the time they took (the held work they ran), the pump's longest pass.
    std::atomic<std::uint64_t> releases{0}, release_us{0}, release_us_max{0}, pass_us_max{0}, release_stalls{0};
    // Queue slot 31 (CopyPageMappingsBatchX): applied at the call, deferred behind held work, deferred ones that
    // failed, and the longest the call waited for the queue's earlier work.
    std::atomic<std::uint64_t> remaps_now{0}, remaps_deferred{0}, remaps_failed{0}, remap_wait_us_max{0};
    // Timestamp writes (write64 flags 1 and 2) landed with the GPU's timestamp, and with the CPU clock at landing.
    std::atomic<std::uint64_t> stamps_gpu{0}, stamps_cpu{0};
    // List slot 71/72 writes handed to the GPU-label path (LEONIDA_GPU_LABELS) of a list these values do not track.
    std::atomic<std::uint64_t> labels_handed{0};
    // Writes landed through the fallbacks (src/value_write_sink.h): in the GPU address arena (an arena offset is never
    // stored to as a host address), and through xmem's own mapping of a page the title's view keeps PAGE_NOACCESS.
    // Both are also counted in writes_landed.
    std::atomic<std::uint64_t> writes_arena{0}, writes_title_pages{0};
    // Memory gates whose GPU-relay (vis_seq = 0) release was downgraded to a CPU-visibility Fence::Signal because a
    // landed write came from a bare write group (no ExecuteCommandLists) or failed the exact-address/width/value check.
    std::atomic<std::uint64_t> gpu_relay_downgraded_bare{0}, gpu_relay_downgraded_val{0};
};

inline Counters& counters() {
    static Counters* c = new Counters;  // immortal: the threads may still count during teardown
    return *c;
}

inline void bump(std::atomic<std::uint64_t>& counter, std::uint64_t by = 1) {
    counter.fetch_add(by, std::memory_order_relaxed);
}

inline void raise_to(std::atomic<std::uint64_t>& counter, std::uint64_t value) {
    std::uint64_t seen = counter.load(std::memory_order_relaxed);
    while (seen < value && !counter.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}

// LEONIDA_LIST_VALUES=0 turns both methods back into the no-ops they were. Read once; a test can set it (lists made
// afterwards follow it).
inline std::atomic<int>& enabled_state() {
    static std::atomic<int> state{-1};
    return state;
}
inline bool enabled() {
    int state = enabled_state().load(std::memory_order_relaxed);
    if (state < 0) {
        char value[8] = {};
        std::size_t length = 0;
        state = getenv_s(&length, value, sizeof(value), "LEONIDA_LIST_VALUES") != 0 || std::strcmp(value, "0") != 0;
        enabled_state().store(state, std::memory_order_relaxed);
    }
    return state != 0;
}
inline void set_enabled(bool on) { enabled_state().store(on ? 1 : 0, std::memory_order_relaxed); }

#if defined(_MSC_VER)
// Out-of-line aligned volatile load: clang-cl without /EHa only catches SEH faults raised by a call inside __try.
// MUST omit `noexcept` (see src/guarded_copy.h): under /EHsc, clang-cl tags `noexcept` callees `nounwind` and emits a
// plain `call` instead of `invoke`, stripping the __except handler so an access violation crashes the process.
__declspec(noinline) inline std::uint64_t load_aligned_volatile(std::uintptr_t address, bool wide) {
    return wide ? *reinterpret_cast<const volatile std::uint64_t*>(address)
                : static_cast<std::uint64_t>(*reinterpret_cast<const volatile std::uint32_t*>(address));
}

// Separate __try frame (no C++ objects with destructors) for aligned reads in read_value().
__declspec(noinline) inline bool read_aligned_volatile_seh(std::uintptr_t address, bool wide, std::uint64_t& out) {
    __try {
        out = load_aligned_volatile(address, wide);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}
#endif

// The value a wait looks at: aligned reads go through the frame table or an SEH-guarded volatile load (one atomic
// access, no syscall), falling back to ReadProcessMemory on unaligned or faulted addresses. The kernel's copy is not
// one access, so a value read while another thread stores it could mix the two: it is read until two reads agree.
inline bool read_value(std::uint64_t address, bool wide, std::uint64_t& value) {
    value = 0;
    if (!address) return false;
    const SIZE_T bytes = wide ? 8 : 4;
    // A page xmem's frame table holds (no host view: src/title_frames.h) is read in its frame, in one access when the
    // value is aligned (it then lies inside one page).
    leonida::title_frames::Frame frame;
    if (address % bytes == 0 && leonida::title_frames::find(static_cast<std::uintptr_t>(address), frame)) {
        value = wide ? reinterpret_cast<const volatile std::uint64_t*>(frame.bytes)[0]
                     : reinterpret_cast<const volatile std::uint32_t*>(frame.bytes)[0];
        return true;
    }
#if defined(_MSC_VER)
    if (address % bytes == 0 && read_aligned_volatile_seh(static_cast<std::uintptr_t>(address), wide, value)) {
        return true;
    }
#endif
    const auto* at = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(address));
    std::uint64_t last = 0;
    for (int attempt = 0; attempt < 4; ++attempt) {
        std::uint64_t now = 0;
        SIZE_T got = 0;
        if (!ReadProcessMemory(GetCurrentProcess(), at, &now, bytes, &got) || got != bytes) return false;
        if (attempt && now == last) break;
        last = now;
    }
    value = last;
    return true;
}

// Memory that cannot be read meets the wait: nothing could ever change it for the GPU either.
inline bool met_now(const Wait& wait) {
    std::uint64_t value = 0;
    if (!read_value(wait.address, wait.wide, value)) return true;
    return console_value_met(wait.comparison, value, wait.reference, wait.wide);
}

// One per queue proxy, made at its first submission of a list part with writes or an unmet wait. The fences are the
// real device's; their values only rise. `gate_value` and `written_value` are advanced by the submitting thread
// under the queue proxy's order lock; the threads only read the values they were handed.
struct QueueValues {
    ID3D12Fence* gate = nullptr;     // the queue waits on it at an unmet wait; the releaser signals it
    ID3D12Fence* written = nullptr;  // the queue signals it behind a group of parts that write
    std::uint64_t gate_value = 0;
    std::uint64_t written_value = 0;
    std::uint64_t last_gpu_stamp = 0;  // the pump's only: the last GPU timestamp landed for this queue

    QueueValues() = default;
    QueueValues(const QueueValues&) = delete;
    QueueValues& operator=(const QueueValues&) = delete;
    ~QueueValues() {
        if (gate) gate->Release();
        if (written) written->Release();
        if (queue_) queue_->Release();
    }

    // Null when a fence cannot be made: the caller then submits as before (waits run on, writes are dropped).
    static std::shared_ptr<QueueValues> create(ID3D12Device* device, ID3D12CommandQueue* queue) {
        if (!device) return nullptr;
        auto values = std::shared_ptr<QueueValues>(new (std::nothrow) QueueValues);
        if (!values) return nullptr;
        if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence),
                                       reinterpret_cast<void**>(&values->gate))) ||
            !values->gate ||
            FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence),
                                       reinterpret_cast<void**>(&values->written))) ||
            !values->written)
            return nullptr;
        LARGE_INTEGER frequency{};
        QueryPerformanceFrequency(&frequency);
        values->qpc_frequency_ = static_cast<std::uint64_t>(frequency.QuadPart);
        UINT64 gpu_frequency = 0;
        if (queue && SUCCEEDED(queue->GetTimestampFrequency(&gpu_frequency)) && gpu_frequency) {
            values->gpu_frequency_ = gpu_frequency;
            queue->AddRef();
            values->queue_ = queue;
            const auto started = std::chrono::steady_clock::now();
            values->calibrate();
            // A queue without calibrated timestamps answers by stalling itself (the layer's fallback): such a queue
            // is calibrated once, here, and not again from the pump.
            values->recalibrate_ = std::chrono::steady_clock::now() - started < std::chrono::milliseconds(2);
        }
        return values;
    }

    // The GPU's timestamp (in the queue's GetTimestampFrequency ticks) for a QueryPerformanceCounter value, from the
    // queue's clock calibration: gpu0 + (qpc - cpu0) * gpu_frequency / qpc_frequency. Without one, the QPC value.
    std::uint64_t gpu_ticks_at(std::uint64_t qpc) {
        const Calibration c = calibration();
        if (!c.cpu0 || !gpu_frequency_ || !qpc_frequency_) return qpc;
        return qpc >= c.cpu0 ? c.gpu0 + scale(qpc - c.cpu0, gpu_frequency_, qpc_frequency_)
                             : c.gpu0 - (std::min)(c.gpu0, scale(c.cpu0 - qpc, gpu_frequency_, qpc_frequency_));
    }

    // The QueryPerformanceCounter value at which the GPU's clock read `ticks`, the other way round. 0 without a
    // calibration.
    std::uint64_t qpc_at(std::uint64_t ticks) {
        const Calibration c = calibration();
        if (!c.cpu0 || !gpu_frequency_ || !qpc_frequency_) return 0;
        return ticks >= c.gpu0 ? c.cpu0 + scale(ticks - c.gpu0, qpc_frequency_, gpu_frequency_)
                               : c.cpu0 - (std::min)(c.cpu0, scale(c.gpu0 - ticks, qpc_frequency_, gpu_frequency_));
    }

    std::uint64_t gpu_frequency() const { return gpu_frequency_; }

private:
    struct Calibration {
        std::uint64_t gpu0 = 0, cpu0 = 0;
    };

    // value * to / from without overflowing 64 bits for any uptime.
    static std::uint64_t scale(std::uint64_t value, std::uint64_t to, std::uint64_t from) {
        const std::uint64_t whole = value / from, part = value % from;
        return whole * to + part * to / from;
    }

    void calibrate() {
        UINT64 gpu = 0, cpu = 0;
        if (!queue_ || FAILED(queue_->GetClockCalibration(&gpu, &cpu)) || !cpu) return;
        std::lock_guard lock(clock_mutex_);
        calibration_ = {gpu, cpu};
        calibrated_at_ = std::chrono::steady_clock::now();
    }

    // The two clocks drift apart by some parts per million: the pump calibrates again once a second.
    Calibration calibration() {
        if (recalibrate_ && std::chrono::steady_clock::now() - calibrated_at_.load() > std::chrono::seconds(1))
            calibrate();
        std::lock_guard lock(clock_mutex_);
        return calibration_;
    }

    ID3D12CommandQueue* queue_ = nullptr;  // the real queue (one reference), for GetClockCalibration
    std::uint64_t gpu_frequency_ = 0, qpc_frequency_ = 0;
    bool recalibrate_ = false;
    std::mutex clock_mutex_;
    Calibration calibration_;
    std::atomic<std::chrono::steady_clock::time_point> calibrated_at_{};
};

// The two threads that land writes and open gates. One pair per process, made on first use; stop() ends them before
// the process exits, so neither is cut off inside the layer (holding QueueHolds' pump lock, say).
// - The pump lands writes whose fence was reached and decides which gates open (met, timed out, or an action's
//   turn). It never signals a gate: it hands them, in each queue's order, to
// - the releaser, which signals them (after running the action of an action gate). The Signal runs the work the
//   layer held behind the gate, which can take a while; the pump goes on meanwhile.
class Pump {
public:
    static Pump& get() {
        static Pump* pump = new Pump;  // immortal: a late submission may still reach it during teardown
        return *pump;
    }

    // Writes that land once `queue->written` reaches `value`. The caller signalled that value on the queue and
    // asked the fence to set wake() on it (SetEventOnCompletion), so the pump needs no polling for writes.
    // `bare` is true when flushed with no ExecuteCommandLists (signal-only pre-writes): such writes cannot satisfy
    // a held consumer via vis_seq = 0 relay because no execute pass covered earlier CPU writes/page remaps.
    void add_writes(std::shared_ptr<QueueValues> queue, std::uint64_t value, std::vector<Write> writes,
                    bool bare = false) {
        if (writes.empty() || exiting_.load(std::memory_order_relaxed)) return;  // stop(): see there
        std::vector<PendingRelay> relays;
        {
            std::lock_guard lock(mutex_);
            const std::uint64_t after_gate = max_pending_gate_locked(queue.get());
            writes_.push_back({std::move(queue), value, std::move(writes), after_gate, bare});
            collect_retroactive_relays_locked(relays);
        }
        apply_retroactive_relays(relays);
        start_or_settle();
    }

    // The queue waits on `queue->gate` for `value`: signalled once every wait is met, or when nothing else can make
    // progress (take_open, src/list_value_progress.h). Callers MUST submit queue->Wait(queue->gate, value) BEFORE
    // calling add_gate() so retroactive relays always see the wait registered in QueueHolds.
    void add_gate(std::shared_ptr<QueueValues> queue, std::uint64_t value, std::vector<Wait> waits) {
        if (exiting_.load(std::memory_order_relaxed)) return;  // stop(): never signalled, see there
        std::vector<PendingRelay> relays;
        {
            std::lock_guard lock(mutex_);
            Gate gate;
            gate.queue = std::move(queue);
            gate.value = value;
            gate.wait_met.assign(waits.size(), 0);
            gate.waits = std::move(waits);
            gate.since = Clock::now();
            gate.held_ms = GetTickCount64();
            gate.presents_at_hold = presents_.load(std::memory_order_relaxed);
            gates_.push_back(std::move(gate));
            collect_retroactive_relays_locked(relays);
        }
        apply_retroactive_relays(relays);
        start_or_settle();
    }

    // The title called PresentX: a present now stands behind the work held so far (src/queue_holds.h, after_held).
    void note_present() {
        presents_.fetch_add(1, std::memory_order_relaxed);
        title_call_ms_.store(GetTickCount64(), std::memory_order_relaxed);
        if (wake_ && started_.load(std::memory_order_relaxed)) SetEvent(wake_);
    }

    // A title queue call (ExecuteCommandLists) in progress: what it submits may meet a held wait. Calls that do not
    // submit work count as the title's activity only (note_present).
    class TitleCall {
    public:
        TitleCall() {
            Pump& pump = get();
            pump.title_calls_.fetch_add(1, std::memory_order_relaxed);
            pump.title_call_ms_.store(GetTickCount64(), std::memory_order_relaxed);
        }
        ~TitleCall() {
            Pump& pump = get();
            pump.title_call_ms_.store(GetTickCount64(), std::memory_order_relaxed);
            pump.title_calls_.fetch_sub(1, std::memory_order_relaxed);
        }
        TitleCall(const TitleCall&) = delete;
        TitleCall& operator=(const TitleCall&) = delete;
    };

    // The queue waits on `queue->gate` for `value`, which the releaser signals after running `action`, once
    // `queue->written` reaches `after` (the caller signalled it on the queue and set wake() on it): something the
    // CPU does at a point of the queue's timeline, after the work before it and before the work after it. No
    // timeout. False when the threads do not run (the caller then does it the synchronous way).
    bool add_action(std::shared_ptr<QueueValues> queue, std::uint64_t value, std::uint64_t after,
                    std::function<void()> action) {
        if (!start()) return false;
        {
            std::lock_guard lock(mutex_);
            Gate gate;
            gate.queue = std::move(queue);
            gate.value = value;
            gate.since = Clock::now();
            gate.held_ms = GetTickCount64();
            gate.presents_at_hold = presents_.load(std::memory_order_relaxed);
            gate.after = after;
            gate.action = std::move(action);
            gates_.push_back(std::move(gate));
        }
        SetEvent(wake_);
        return true;
    }

    // A write still in flight that will meet `wait` when it lands: the fence and value whose completion lands it
    // (the earliest non-bare write with `after_gate == 0` whose Signal has already reached the GPU, so a wait never
    // relays onto a write held behind an unresolved gate, title fence, or relayed wait and hides a cycle from
    // list_value_progress). False when there is none.
    bool relay(const Wait& wait, ID3D12Fence*& fence, std::uint64_t& value) {
        std::lock_guard lock(mutex_);
        for (const WriteGroup& group : writes_)
            if (!group.bare && group.after_gate == 0 && signal_submitted(group.queue->written, group.value) &&
                group_meets_value(group, wait)) {
                fence = group.queue->written;
                value = group.value;
                return true;
            }
        return false;
    }

    // True while `queue` has at least one pending gate (memory wait or deferred action) in `gates_`.
    bool has_pending_gate(const QueueValues* queue) {
        std::lock_guard lock(mutex_);
        return max_pending_gate_locked(queue) != 0;
    }

    HANDLE wake() const { return wake_; }

    // stop() ran: nothing new is landed or opened (the process is ending).
    bool stopped() const { return exiting_.load(std::memory_order_relaxed); }

    // Starts the threads if they are not running yet; true while they run.
    bool start() {
        std::call_once(start_, [this] {
            if (wake_) {
                thread_ = CreateThread(nullptr, 0, &Pump::pump_main, this, 0, nullptr);
                if (thread_) releaser_ = CreateThread(nullptr, 0, &Pump::releaser_main, this, 0, nullptr);
                if (thread_ && !releaser_) {  // the pump alone would wait for a releaser forever
                    stop_.store(true, std::memory_order_relaxed);
                    SetEvent(wake_);
                    WaitForSingleObject(thread_, INFINITE);
                    CloseHandle(thread_);
                    thread_ = nullptr;
                }
            }
            if (!releaser_)
                std::fprintf(stderr, "[rt] d3d12_xs: no threads for list memory writes and waits (error %lu): "
                                     "writes land at submission and waits run on\n", GetLastError());
            else
                std::fprintf(stderr, "[rt] d3d12_xs: list memory writes land after their part ran, waits hold their "
                                     "queue until met (released unmet only when nothing else can make progress)\n");
            started_.store(releaser_ != nullptr, std::memory_order_relaxed);
        });
        return releaser_ && !stop_.load(std::memory_order_relaxed);
    }

    // Test helper: true once nothing is in flight, polling for up to `ms`.
    bool idle(unsigned ms) {
        const auto until = Clock::now() + std::chrono::milliseconds(ms);
        for (;;) {
            {
                std::lock_guard lock(mutex_);
                std::lock_guard release(release_mutex_);
                if (writes_.empty() && gates_.empty() && !busy_ && releases_.empty() && !releasing_) return true;
            }
            if (Clock::now() >= until) return false;
            if (wake_) SetEvent(wake_);
            Sleep(1);
        }
    }

    // Before the process exits: both threads finish what they are doing (a held submission the releaser is running,
    // say) and end, waiting up to `ms` for them. Gates not signalled yet stay shut and their actions do not run, and
    // writes and gates added afterwards are dropped: signalling any of them from another thread could open a gate
    // whose remap was skipped, or signal a gate value above one still to come. The queues' held work is not run at
    // exit. A gate held at the time (nothing ever wrote its value) does not delay this: the pump never blocks on one.
    void stop(unsigned ms) {
        if (exiting_.exchange(true, std::memory_order_relaxed)) return;
        stop_.store(true, std::memory_order_relaxed);
        if (wake_) SetEvent(wake_);
        {
            std::lock_guard release(release_mutex_);
        }
        release_ready_.notify_all();
        HANDLE threads[2];
        DWORD count = 0;
        if (thread_) threads[count++] = thread_;
        if (releaser_) threads[count++] = releaser_;
        if (count && WaitForMultipleObjects(count, threads, TRUE, ms) == WAIT_TIMEOUT) {
            std::fprintf(stderr, "[rt] d3d12_xs: list value threads still busy after %u ms at exit\n", ms);
            return;
        }
        // The threads have ended: what they left (gates that stay shut, writes that never land) lets go of its queues
        // and fences now, unsignalled and unlanded. Destroyed outside the locks.
        std::deque<Gate> gates;
        std::deque<WriteGroup> writes;
        std::deque<Release> releases;
        {
            std::lock_guard lock(mutex_);
            gates.swap(gates_);
            writes.swap(writes_);
        }
        {
            std::lock_guard release(release_mutex_);
            releases.swap(releases_);
        }
        if (!gates.empty())
            std::fprintf(stderr, "[rt] d3d12_xs: %zu list value gates still held at exit stay shut\n", gates.size());
    }

    enum class LandedMatch : std::uint8_t { none, gpu_met, bare, val_mismatch };

    struct LandedRange {
        std::uint64_t address = 0;
        std::uint64_t value = 0;
        std::uint8_t bytes = 0;
        bool exact_value = false;  // true for WriteKind::value (false for timestamps)
        bool bare = false;         // true when flushed with no ExecuteCommandLists
    };

    // Classifies how `landed` (in chronological landing order) overlaps `wait`:
    // - `none`: no landed range overlaps `[wait.address, wait.address + need)`.
    // - `bare`: at least one overlapping landed range came from a bare write group (no ExecuteCommandLists).
    // - `gpu_met`: no overlapping range is bare, and the latest overlapping landed write has exact address, exact
    //   width, `exact_value`, and satisfies `console_value_met`.
    // - `val_mismatch`: an overlapping non-bare write landed, but the latest one was a timestamp, differed in
    //   address/width, or did not satisfy `console_value_met`.
    static LandedMatch match_landed(const Wait& wait, std::span<const LandedRange> landed) {
        const std::uint64_t need = wait.wide ? 8u : 4u;
        if (!wait.address || wait.address > UINT64_MAX - need) return LandedMatch::none;
        const std::uint64_t wait_end = wait.address + need;
        const LandedRange* latest = nullptr;
        for (std::size_t i = landed.size(); i-- > 0;) {
            const LandedRange& r = landed[i];
            if (!r.bytes || r.address > UINT64_MAX - r.bytes) continue;
            if (r.address >= wait_end || wait.address >= r.address + r.bytes) continue;
            if (r.bare) return LandedMatch::bare;
            if (!latest) latest = &r;
        }
        if (!latest) return LandedMatch::none;
        if (latest->exact_value && latest->address == wait.address && latest->bytes == need &&
            console_value_met(wait.comparison, latest->value, wait.reference, wait.wide))
            return LandedMatch::gpu_met;
        return LandedMatch::val_mismatch;
    }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr unsigned kPollMs = 1;             // while a gate waits for memory nobody tells us about
    static constexpr unsigned kLostCheckMs = 25;       // throttle take_open() device-loss GetCompletedValue() polling
    static constexpr std::size_t kMaxLate = 64;        // waits released unmet, watched for whether memory meets them
    static constexpr unsigned kLateWatchMs = 10000;    // ... for this long after the release (a measurement only)
    static constexpr std::uint64_t kStallMs = 1000;    // a gate Signal this long is reported (watch_releaser)

    struct WriteGroup {
        std::shared_ptr<QueueValues> queue;
        std::uint64_t value;
        std::vector<Write> writes;
        std::uint64_t after_gate = 0;  // highest pending gate value on `queue` ahead of this write group
        bool bare = false;             // true when flushed with no ExecuteCommandLists (signal-only pre-write)
    };
    struct Gate {
        std::shared_ptr<QueueValues> queue;
        std::uint64_t value = 0;
        std::vector<Wait> waits;
        std::vector<std::uint8_t> wait_met;  // per-wait met tracking: transitions 0->1 checked against Pump::land()
        bool cpu_met = false;                // true if any wait became met without a qualifying non-bare GPU write
        bool relaying = false;               // true while add_writes()/add_gate() is applying a retroactive relay
        Clock::time_point since{};
        std::uint64_t held_ms = 0;           // GetTickCount64 when it was held
        std::uint64_t presents_at_hold = 0;  // the title's present count then
        std::uint64_t after = 0;       // action gates: the queue's `written` value the action runs behind
        std::function<void()> action;  // null: a memory wait
    };
    struct Release {
        std::shared_ptr<QueueValues> queue;
        std::uint64_t value;
        std::function<void()> action;
        bool gpu_relay = false;  // true strictly when every wait transitioned false->true via a qualifying GPU write
    };
    struct PendingRelay {
        std::shared_ptr<QueueValues> gate_queue;
        std::uint64_t gate_value = 0;
        std::size_t unmet_waits = 0;
        std::vector<std::shared_ptr<QueueValues>> writer_queues;
        std::vector<RelayTarget> targets;
    };
    struct Late {
        Wait wait;
        Clock::time_point released;
    };

    static bool group_meets_value(const WriteGroup& group, const Wait& wait) {
        const std::uint64_t need = wait.wide ? 8u : 4u;
        if (!wait.address || wait.address > UINT64_MAX - need) return false;
        const std::uint64_t wait_end = wait.address + need;
        for (std::size_t i = group.writes.size(); i-- > 0;) {
            const Write& w = group.writes[i];
            if (!w.bytes || w.address > UINT64_MAX - w.bytes) continue;
            if (w.address >= wait_end || wait.address >= w.address + w.bytes) continue;
            return w.kind == WriteKind::value && w.address == wait.address && w.bytes >= need &&
                   console_value_met(wait.comparison, w.value, wait.reference, wait.wide);
        }
        return false;
    }

    // Finds pending memory gates whose unmet waits ALL match in-flight non-bare WriteGroups with
    // `group.after_gate == 0 && group.queue.get() != gate.queue.get()` whose Signal has already reached the GPU
    // (strictly cycle-free: a writer held behind a title fence or relayed wait is never relayed onto) and marks them
    // `relaying = true` so they can be redirected in QueueHolds outside mutex_. Called with mutex_ held.
    void collect_retroactive_relays_locked(std::vector<PendingRelay>& out) {
        if (!can_relay_wait() || exiting_.load(std::memory_order_relaxed) || gates_.empty() || writes_.empty()) return;
        for (Gate& gate : gates_) {
            if (gate.action || gate.cpu_met || gate.relaying || gate.waits.empty()) continue;
            std::vector<std::shared_ptr<QueueValues>> writer_queues;
            std::vector<RelayTarget> targets;
            std::size_t unmet_count = 0;
            bool all_matched = true;
            for (std::size_t wi = 0; wi < gate.waits.size(); ++wi) {
                if (wi < gate.wait_met.size() && gate.wait_met[wi]) {
                    if (met_now(gate.waits[wi])) continue;
                    gate.wait_met[wi] = 0;
                }
                ++unmet_count;
                const WriteGroup* matched = nullptr;
                for (const WriteGroup& group : writes_) {
                    if (group.bare || group.after_gate != 0 || group.queue.get() == gate.queue.get()) continue;
                    if (!signal_submitted(group.queue->written, group.value)) continue;
                    if (group_meets_value(group, gate.waits[wi])) {
                        matched = &group;
                        break;
                    }
                }
                if (!matched) {
                    all_matched = false;
                    break;
                }
                ID3D12Fence* rep_fence = matched->queue->written;
                const std::uint64_t rep_val = matched->value;
                bool merged = false;
                for (RelayTarget& t : targets) {
                    if (t.fence == rep_fence) {
                        if (rep_val > t.value) t.value = rep_val;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    writer_queues.push_back(matched->queue);
                    targets.push_back({rep_fence, rep_val});
                }
            }
            if (all_matched && unmet_count > 0 && !targets.empty()) {
                gate.relaying = true;
                out.push_back({gate.queue, gate.value, unmet_count, std::move(writer_queues), std::move(targets)});
            }
        }
    }

    // Applies collected retroactive wait redirects outside mutex_, removing succeeded gates from `gates_` so
    // choose_release() never treats them as stuck, and restoring `relaying = false` if a redirect was declined.
    void apply_retroactive_relays(std::vector<PendingRelay>& relays) {
        if (relays.empty()) return;
        for (PendingRelay& r : relays) {
            const bool ok = relay_gate_wait(r.gate_queue->gate, r.gate_value, r.targets);
            std::lock_guard lock(mutex_);
            for (auto it = gates_.begin(); it != gates_.end(); ++it) {
                if (it->queue.get() == r.gate_queue.get() && it->value == r.gate_value) {
                    if (ok) {
                        gates_.erase(it);
                        bump(counters().waits_relayed, r.unmet_waits);
                        bump(counters().gates_met);
                        last_progress_ms_ = GetTickCount64();
                        last_progress_at_ = Clock::now();
                    } else {
                        it->relaying = false;
                    }
                    break;
                }
            }
        }
    }

    Pump() {
        wake_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    }

    // Without the threads (none could be made, or stop() ran) nothing could land later: what is queued is settled
    // right here, writes at once and gates opened, which is the order before this file, not a hang.
    void start_or_settle() {
        if (start()) {
            SetEvent(wake_);
            return;
        }
        if (exiting_.load(std::memory_order_relaxed)) return;
        // One thread at a time, so that the gates are signalled in order.
        std::lock_guard settle(settle_mutex_);
        pass(true);
    }

    static DWORD WINAPI pump_main(LPVOID self) {
        static_cast<Pump*>(self)->run();
        return 0;
    }
    static DWORD WINAPI releaser_main(LPVOID self) {
        static_cast<Pump*>(self)->release_loop();
        return 0;
    }

    void run() {
        while (!stop_.load(std::memory_order_relaxed)) {
            bool polling = false, writes = false;
            {
                std::lock_guard lock(mutex_);
                polling = !gates_.empty() || !late_.empty();
                writes = !writes_.empty();
            }
            if (polling && timer_) {
                LARGE_INTEGER due{};
                due.QuadPart = -static_cast<LONGLONG>(kPollMs) * 10000;  // relative, 100 ns units
                SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE);
                const HANDLE handles[2] = {wake_, timer_};
                WaitForMultipleObjects(2, handles, FALSE, INFINITE);
            } else {
                // Writes wake us through SetEventOnCompletion; the timeout is only a safety net (and, while the
                // releaser is inside a Signal, how often watch_releaser looks at it).
                const bool releasing = signal_since_ms_.load(std::memory_order_relaxed) != 0;
                WaitForSingleObject(wake_, polling ? kPollMs : writes ? 50 : releasing ? 500 : INFINITE);
            }
            if (stop_.load(std::memory_order_relaxed)) break;
            const leonida::submit_phases::WorkerScope busy(leonida::submit_phases::worker_value_pump);
            pass(false);
            watch_releaser();
            summarize();
        }
    }

    // A gate Signal that does not return holds every later gate of every queue (the releaser signals them in turn):
    // said once per stall, with the thread, for a debugger.
    void watch_releaser() {
        const std::uint64_t since = signal_since_ms_.load(std::memory_order_relaxed);
        if (!since) {
            stall_logged_ = false;
            return;
        }
        // `since` is the start tick with its low bit set (never 0 while inside), so it can be one past now.
        const std::uint64_t now = GetTickCount64();
        const std::uint64_t ms = now > since ? now - since : 0;
        if (ms < kStallMs || stall_logged_) return;
        stall_logged_ = true;
        bump(counters().release_stalls);
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] d3d12_xs: the releaser (thread %lu) has been inside one gate Signal (value "
                                 "%llu) for %llu ms: the work the layer held behind the gate has not run\n",
                         releaser_tid_.load(std::memory_order_relaxed),
                         static_cast<unsigned long long>(signal_value_.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(ms));
    }

    // Signals the gates the pump opened, in the order it opened them (each queue's gate values rise in that order).
    void release_loop() {
        releaser_tid_.store(GetCurrentThreadId(), std::memory_order_relaxed);
        for (;;) {
            std::deque<Release> batch;
            {
                std::unique_lock lock(release_mutex_);
                release_ready_.wait(lock, [this] {
                    return !releases_.empty() || stop_.load(std::memory_order_relaxed);
                });
                if (stop_.load(std::memory_order_relaxed)) return;
                batch.swap(releases_);
                releasing_ = true;
            }
            SetEvent(wake_);  // the pump may be in an untimed wait: it watches the Signals from here on
            // Our thread: its Signals (and the batches they release) are not the title's, in the "submit frame" line.
            const leonida::submit_phases::WorkerScope busy(leonida::submit_phases::worker_value_pump);
            struct PendingReleaseGuard {
                std::atomic<std::size_t>* count;
                std::size_t remaining;
                ~PendingReleaseGuard() {
                    if (remaining) count->fetch_sub(remaining, std::memory_order_release);
                }
            } pending_guard{&pending_releases_, batch.size()};
            for (Release& release : batch) {
                if (stop_.load(std::memory_order_relaxed)) break;
                signal_value_.store(release.value, std::memory_order_relaxed);
                signal_since_ms_.store(GetTickCount64() | 1, std::memory_order_relaxed);  // never 0 while inside
                signal(release);
                signal_since_ms_.store(0, std::memory_order_relaxed);
                pending_releases_.fetch_sub(1, std::memory_order_release);
                --pending_guard.remaining;
            }
            std::lock_guard lock(release_mutex_);
            releasing_ = false;
        }
    }

    // The action (if any), then the gate's Signal, which runs whatever the layer held behind it.
    static void signal(const Release& release) {
        const auto started = Clock::now();
        if (release.action) release.action();
        signal_gate_fence(release.queue->gate, release.value, release.gpu_relay);
        const auto us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - started).count());
        Counters& c = counters();
        bump(c.releases);
        bump(c.release_us, us);
        raise_to(c.release_us_max, us);
    }

    // Write groups whose fence was reached, taken off the list in submission order (per queue, up to the first one
    // not reached). The fences are read newest group first, a fence again for an older group its last reading does
    // not cover: if a group's work waited for an older group's (on another queue), the older group's reading comes
    // later than the newer one's, so it cannot read as not done while the newer one reads as done. Called with
    // mutex_ held.
    void take_landed(bool force, std::vector<WriteGroup>& landing, bool& saw_lost) {
        saw_lost = false;
        const std::size_t count = writes_.size();
        if (!count) return;
        std::vector<char> reached(count, force ? 1 : 0);
        if (!force) {
            struct Reading {
                const QueueValues* queue;
                std::uint64_t completed;
            };
            std::vector<Reading> readings;
            for (std::size_t i = count; i-- > 0;) {
                const WriteGroup& group = writes_[i];
                auto it = std::find_if(readings.begin(), readings.end(),
                                       [&](const Reading& r) { return r.queue == group.queue.get(); });
                if (it == readings.end()) {
                    readings.push_back({group.queue.get(), group.queue->written->GetCompletedValue()});
                    it = readings.end() - 1;
                } else if (it->completed < group.value) {
                    it->completed = group.queue->written->GetCompletedValue();
                }
                if (it->completed == UINT64_MAX) saw_lost = true;
                reached[i] = it->completed >= group.value;
            }
        }
        std::deque<WriteGroup> rest;
        std::vector<const QueueValues*> blocked;
        for (std::size_t i = 0; i < count; ++i) {
            WriteGroup& group = writes_[i];
            const QueueValues* queue = group.queue.get();
            const bool queue_blocked = std::find(blocked.begin(), blocked.end(), queue) != blocked.end();
            if (reached[i] && !queue_blocked) {
                landing.push_back(std::move(group));
            } else {
                if (!queue_blocked) blocked.push_back(queue);
                rest.push_back(std::move(group));
            }
        }
        writes_.swap(rest);
    }

    // Highest pending gate value currently in `gates_` for `queue` (0 if none). Called with mutex_ held.
    std::uint64_t max_pending_gate_locked(const QueueValues* queue) const {
        std::uint64_t highest = 0;
        for (const Gate& g : gates_)
            if (g.queue.get() == queue && g.value > highest) highest = g.value;
        return highest;
    }

    // The gates whose waits are met or whose action's turn has come, taken off the list in each queue's order (a
    // queue's gate values rise in submission order, so a later one must not be signalled first: it would open the
    // earlier one too). A memory gate has no timeout: when no gate opens and nothing else can make progress, one held
    // gate may go without its value by the rules of src/list_value_progress.h, and every gate goes once the device is
    // lost. `force` (no threads): every gate, now. Called with mutex_ held.
    void take_open(bool force, bool landed_any, bool saw_lost, std::span<const LandedRange> landed_ranges,
                   std::vector<Release>& opening) {
        if (gates_.empty()) return;
        const auto now = Clock::now();
        // Device loss: the fences read UINT64_MAX and no write lands for real any more; nothing held can be met.
        // Throttled to kLostCheckMs (and deduplicated per queue) when take_landed() did not already report loss.
        bool lost = saw_lost;
        if (!force && !lost &&
            (last_lost_check_ == Clock::time_point{} ||
             now - last_lost_check_ >= std::chrono::milliseconds(kLostCheckMs))) {
            last_lost_check_ = now;
            std::vector<const QueueValues*> checked_queues;
            for (const Gate& gate : gates_) {
                const QueueValues* q = gate.queue.get();
                if (std::find(checked_queues.begin(), checked_queues.end(), q) != checked_queues.end()) continue;
                checked_queues.push_back(q);
                if (q->written->GetCompletedValue() == UINT64_MAX) {
                    lost = true;
                    break;
                }
            }
        }
        std::vector<const QueueValues*> blocked;
        std::vector<bool> opened(gates_.size(), false);
        bool any_relaying = false;
        for (std::size_t idx = 0; idx < gates_.size(); ++idx) {
            Gate& gate = gates_[idx];
            const QueueValues* queue = gate.queue.get();
            if (std::find(blocked.begin(), blocked.end(), queue) != blocked.end()) {
                // Record GPU-landed wait transitions on blocked later gates so they are not misclassified as CPU-met
                // once an earlier gate on the same queue opens on a subsequent pass (and record bare/value downgrades).
                if (!force && !lost && !gate.action && !gate.relaying && !landed_ranges.empty()) {
                    if (gate.wait_met.size() != gate.waits.size()) gate.wait_met.assign(gate.waits.size(), 0);
                    for (std::size_t wi = 0; wi < gate.waits.size(); ++wi) {
                        if (gate.wait_met[wi]) continue;
                        const LandedMatch match = match_landed(gate.waits[wi], landed_ranges);
                        if (match != LandedMatch::none && met_now(gate.waits[wi])) {
                            gate.wait_met[wi] = 1;
                            if (match != LandedMatch::gpu_met) {
                                if (!gate.cpu_met) {
                                    if (match == LandedMatch::bare)
                                        bump(counters().gpu_relay_downgraded_bare);
                                    else
                                        bump(counters().gpu_relay_downgraded_val);
                                }
                                gate.cpu_met = true;
                            }
                        }
                    }
                }
                continue;
            }
            if (!force && !lost && gate.relaying) {
                any_relaying = true;
                blocked.push_back(queue);
                continue;
            }
            bool open = force || lost;
            bool gpu_relay = false;
            if (gate.action) {
                open = open || queue->written->GetCompletedValue() >= gate.after;
            } else {
                if (gate.wait_met.size() != gate.waits.size()) gate.wait_met.assign(gate.waits.size(), 0);
                bool met = true;
                for (std::size_t wi = 0; wi < gate.waits.size(); ++wi) {
                    const Wait& wait = gate.waits[wi];
                    if (met_now(wait)) {
                        if (!gate.wait_met[wi]) {
                            gate.wait_met[wi] = 1;
                            const LandedMatch match = match_landed(wait, landed_ranges);
                            if (match != LandedMatch::gpu_met) {
                                if (!gate.cpu_met) {
                                    if (match == LandedMatch::bare)
                                        bump(counters().gpu_relay_downgraded_bare);
                                    else if (match == LandedMatch::val_mismatch)
                                        bump(counters().gpu_relay_downgraded_val);
                                }
                                gate.cpu_met = true;
                            }
                        }
                    } else {
                        gate.wait_met[wi] = 0;
                        met = false;
                    }
                }
                if (met || force)
                    note_met_gate(gate, now);
                else if (lost)
                    note_released(gate, Reason::lost, now);
                open = open || met;
                // Strictly vis_seq = 0 only when every wait transitioned false -> true via Pump::land().
                gpu_relay = !force && !lost && !gate.action && !gate.waits.empty() && !gate.cpu_met;
            }
            if (open) {
                opening.push_back({std::move(gate.queue), gate.value, std::move(gate.action), gpu_relay});
                opened[idx] = true;
            } else {
                blocked.push_back(queue);
            }
        }
        // Nothing opened: may a held gate go without its value? Only when nothing else can make progress.
        if (opening.empty() && !force && !lost && !any_relaying) {
            const std::size_t chosen = choose_release(landed_any);
            if (chosen < gates_.size()) {
                Gate& gate = gates_[chosen];
                opening.push_back({std::move(gate.queue), gate.value, nullptr, false});
                opened[chosen] = true;
            }
        }
        if (!opening.empty()) {
            std::deque<Gate> rest;
            for (std::size_t idx = 0; idx < gates_.size(); ++idx)
                if (!opened[idx]) rest.push_back(std::move(gates_[idx]));
            gates_.swap(rest);
        }
    }

    // The progress rules over what is in flight (src/list_value_progress.h): the index of the gate that goes, noted
    // and logged, or gates_.size(). Called with mutex_ held, after a pass that opened nothing.
    std::size_t choose_release(bool landed_any) {
        namespace lvp = leonida::list_value_progress;
        const auto now = Clock::now();
        const std::uint64_t now_ms = GetTickCount64();
        lvp::Activity activity;
        activity.releasing = landed_any || pending_releases_.load(std::memory_order_acquire) != 0;
        activity.title_submitting =
            title_calls_.load(std::memory_order_relaxed) != 0 || leonida::queue_holds::any_progress();
        if (activity.releasing || activity.title_submitting) {
            last_progress_ms_ = now_ms;
            last_progress_at_ = now;
            return gates_.size();  // the cheap answer first
        }
        activity.presents = presents_.load(std::memory_order_relaxed);
        activity.now_ms = now_ms;
        activity.title_call_ms = (std::max)(title_call_ms_.load(std::memory_order_relaxed), last_progress_ms_);

        std::size_t total_writes = 0;
        for (const WriteGroup& wg : writes_) total_writes += wg.writes.size();
        std::vector<lvp::PendingWrite> flat_writes;
        std::vector<lvp::PendingWriteGroup> groups;
        flat_writes.reserve(total_writes);
        groups.reserve(writes_.size());
        for (const WriteGroup& wg : writes_) {
            const std::size_t start = flat_writes.size();
            for (const Write& w : wg.writes)
                flat_writes.push_back({w.address, w.value, w.bytes, w.kind != WriteKind::value});
            // Running or already completed (waiting for the next pass to land): its Signal reached the GPU, or the
            // GPU retired it between take_landed() and here. Either way progress is guaranteed; if already done, wake
            // the pump immediately so take_landed() lands it before considering any unmet release.
            const UINT64 done = wg.queue->written->GetCompletedValue();
            if (done != UINT64_MAX && (done >= wg.value || signal_submitted(wg.queue->written, wg.value))) {
                last_progress_ms_ = now_ms;
                last_progress_at_ = now;
                if (done >= wg.value && wake_) SetEvent(wake_);
                return gates_.size();
            }
            groups.push_back({wg.queue.get(), wg.after_gate, false,
                              std::span<const lvp::PendingWrite>(flat_writes).subspan(start, wg.writes.size())});
        }
        std::size_t total_waits = 0;
        for (const Gate& g : gates_) total_waits += g.waits.size();
        std::vector<lvp::WaitPredicate> flat_waits;
        flat_waits.reserve(total_waits);
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        ranges.reserve(gates_.size());
        for (const Gate& g : gates_) {
            const std::size_t start = flat_waits.size();
            for (const Wait& w : g.waits)
                if (!met_now(w)) flat_waits.push_back({w.address, w.reference, w.comparison, w.wide});
            ranges.emplace_back(start, flat_waits.size() - start);
        }
        std::vector<lvp::PendingGate> view;
        view.reserve(gates_.size());
        for (std::size_t i = 0; i < gates_.size(); ++i) {
            const Gate& g = gates_[i];
            const bool action = static_cast<bool>(g.action);
            if (action) {
                const UINT64 done = g.queue->written->GetCompletedValue();
                if (done != UINT64_MAX && (done >= g.after || signal_submitted(g.queue->written, g.after))) {
                    last_progress_ms_ = now_ms;
                    last_progress_at_ = now;
                    if (done >= g.after && wake_) SetEvent(wake_);
                    return gates_.size();
                }
            }
            view.push_back({g.queue.get(), g.value, action, false,
                            std::span<const lvp::WaitPredicate>(flat_waits).subspan(ranges[i].first, ranges[i].second),
                            g.presents_at_hold, g.held_ms});
        }
        const lvp::Decision decision = lvp::decide(groups, view, activity, console_value_met);
        if (decision.reason == lvp::Reason::hold || decision.gate >= gates_.size()) return gates_.size();
        // Gate ONLY Reason::present on a short high-resolution quiet window after the last observed progress (leaving
        // list_value_progress::decide() pure for unit tests) so sub-ms races from deferred CPU Fence::Signal
        // callbacks or post-PresentX CPU writes settle before releasing a gate unmet. Using Clock::now() (QPC) instead
        // of GetTickCount64() avoids paying a full 15.625 ms Windows system tick per unmet gate.
        constexpr auto kPresentQuiet = std::chrono::milliseconds(2);
        if (decision.reason == lvp::Reason::present && last_progress_at_ != Clock::time_point{} &&
            now - last_progress_at_ < kPresentQuiet) {
            return gates_.size();
        }
        const Reason reason = gates_[decision.gate].queue->written->GetCompletedValue() == UINT64_MAX
                                  ? Reason::lost
                              : decision.reason == lvp::Reason::cycle   ? Reason::cycle
                              : decision.reason == lvp::Reason::present ? Reason::present
                                                                        : Reason::stalled;
        note_released(gates_[decision.gate], reason, Clock::now());
        return decision.gate;
    }

    // Writes landed, then gates opened: the pump's one step. `force` runs on the caller's thread when the threads do
    // not, and signals there too.
    void pass(bool force) {
        const auto started = Clock::now();
        std::vector<WriteGroup> landing;
        bool saw_lost = false;
        {
            std::lock_guard lock(mutex_);
            busy_ = true;
            take_landed(force, landing, saw_lost);
        }
        const bool landed_any = !landing.empty();
        std::vector<LandedRange> landed_ranges;
        for (const WriteGroup& group : landing) land(group, landed_ranges);
        std::vector<Release> opening;
        std::vector<PendingRelay> relays;
        {
            std::lock_guard lock(mutex_);
            watch_late();
            take_open(force, landed_any, saw_lost, landed_ranges, opening);
            if (!force && !opening.empty())
                pending_releases_.fetch_add(opening.size(), std::memory_order_release);
            // Retry retroactive GPU-to-GPU relaying once async_worker or a non-cyclic title fence submits a previously
            // unsubmitted WriteGroup (still 100% cycle-free: collect_retroactive_relays_locked requires
            // signal_submitted()).
            if (!force && !saw_lost && !gates_.empty() && !writes_.empty())
                collect_retroactive_relays_locked(relays);
        }
        if (!opening.empty()) {
            if (force) {
                for (const Release& release : opening) signal(release);
            } else {
                {
                    std::lock_guard release(release_mutex_);
                    for (Release& r : opening) releases_.push_back(std::move(r));
                }
                release_ready_.notify_one();
            }
        }
        apply_retroactive_relays(relays);
        if (!force)
            raise_to(counters().pass_us_max,
                     static_cast<std::uint64_t>(
                         std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - started).count()));
        std::lock_guard lock(mutex_);
        busy_ = false;
    }

    // One line every 10 s while there is traffic, for boot logs.
    void summarize() {
        const auto now = Clock::now();
        if (now < next_summary_) return;
        next_summary_ = now + std::chrono::seconds(10);
        const Counters& c = counters();
        const auto get = [](const std::atomic<std::uint64_t>& v) {
            return static_cast<unsigned long long>(v.load(std::memory_order_relaxed));
        };
        char oldest[160];
        {
            std::lock_guard lock(mutex_);
            describe_oldest(oldest, sizeof(oldest));
        }
        std::fprintf(stderr,
                     "[rt] d3d12_xs: list values so far: %llu writes recorded, %llu landed, %llu failed; %llu waits "
                     "recorded, %llu met at submission, %llu relayed; %llu gates held, %llu met, %llu released unmet "
                     "(%llu because nothing else could run at a present, %llu in a cycle, %llu with the title stalled, "
                     "%llu at device loss; %llu met after release); %llu cuts (%llu deferred to a query's end, %llu "
                     "failed), %llu on bundles; releaser %llu signals, %.1f ms, longest %.2f ms, %llu stalls; longest pump pass "
                     "%.2f ms; %llu page remaps at the call (longest wait %.2f ms), %llu deferred (%llu failed); "
                     "timestamps %llu from the GPU, %llu from the CPU clock; gpu-relay downgraded %llu bare, %llu value%s\n",
                     get(c.writes_recorded), get(c.writes_landed), get(c.writes_failed), get(c.waits_recorded),
                     get(c.waits_met_at_submit), get(c.waits_relayed), get(c.gates_held), get(c.gates_met),
                     get(c.gates_released), get(c.released_present), get(c.released_cycle), get(c.released_stalled),
                     get(c.released_lost), get(c.met_after_release), get(c.cuts),
                     get(c.cuts_deferred), get(c.cut_failures), get(c.bundle_ops), get(c.releases),
                     get(c.release_us) / 1000.0, get(c.release_us_max) / 1000.0, get(c.release_stalls),
                     get(c.pass_us_max) / 1000.0,
                     get(c.remaps_now), get(c.remap_wait_us_max) / 1000.0, get(c.remaps_deferred),
                     get(c.remaps_failed), get(c.stamps_gpu), get(c.stamps_cpu),
                     get(c.gpu_relay_downgraded_bare), get(c.gpu_relay_downgraded_val), oldest);
    }

    // A timestamp write's value: the GPU's timestamp for the write's place in its list when the GPU wrote one, else
    // the CPU's clock now. Flag 1 is in the queue's GetTimestampFrequency ticks; flag 2 (the system timestamp) is a
    // QueryPerformanceCounter value, the GPU's timestamp turned into one through the queue's clock calibration (never
    // later than now: the GPU got there before its fence was seen passed).
    static std::uint64_t stamp(QueueValues& queue, const Write& write) {
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        const auto qpc = static_cast<std::uint64_t>(now.QuadPart);
        const std::uint64_t ticks = write.stamps ? write.stamps->read(write.slot) : 0;
        Counters& c = counters();
        if (write.kind == WriteKind::gpu_timestamp) {
            if (ticks) {
                bump(c.stamps_gpu);
                return ticks;
            }
            bump(c.stamps_cpu);
            return queue.gpu_ticks_at(qpc);
        }
        if (ticks) {
            if (const std::uint64_t at = queue.qpc_at(ticks)) {
                bump(c.stamps_gpu);
                return (std::min)(at, qpc);
            }
        }
        bump(c.stamps_cpu);
        return qpc;
    }

    // The first few groups with two GPU timestamps or more, and then one in 1000: how far apart the GPU took them, to
    // show in a boot log that the title's begin and end timestamps are its GPU work's, not one landing time.
    static void note_stamps(QueueValues& queue, const WriteGroup& group) {
        std::uint64_t first = 0, last = 0;
        unsigned count = 0;
        for (const Write& write : group.writes) {
            if (write.kind != WriteKind::gpu_timestamp || !write.stamps) continue;
            const std::uint64_t ticks = write.stamps->read(write.slot);
            if (!ticks) continue;
            if (!count++) first = ticks;
            last = ticks;
        }
        if (!count) return;
        const std::uint64_t previous = queue.last_gpu_stamp;
        queue.last_gpu_stamp = last;
        static std::atomic<std::uint64_t> groups{0};
        const std::uint64_t n = groups.fetch_add(1, std::memory_order_relaxed);
        if (count < 2 || (n >= 6 && n % 1000 != 0)) return;
        const double ms_per_tick = queue.gpu_frequency() ? 1000.0 / static_cast<double>(queue.gpu_frequency()) : 0.0;
        std::fprintf(stderr, "[rt] d3d12_xs: %u GPU timestamps landed together span %.3f ms (the first %.3f ms after "
                             "the queue's previous one)\n",
                     count, static_cast<double>(last - first) * ms_per_tick,
                     previous && first >= previous ? static_cast<double>(first - previous) * ms_per_tick : 0.0);
    }

    // A write's target, in this order (src/value_write_sink.h):
    // - an offset in the GPU address arena (a default-heap buffer): the device writes its own mapping. Asked before
    //   any host store, since a host store at an arena offset would write whatever host memory is at that number.
    //   One the arena refuses (its reserved start, a sparse buffer) is dropped.
    // - the title's memory: kernel_writes::store, as before.
    // - a page of xmem's that the title's view keeps PAGE_NOACCESS, where that store faults: xmem writes its own
    //   mapping of the physical page.
    void land(const WriteGroup& group, std::vector<LandedRange>& landed_ranges) {
        note_stamps(*group.queue, group);
        for (const Write& write : group.writes) {
            const std::uint64_t value = write.kind == WriteKind::value ? write.value : stamp(*group.queue, write);
            void* const target = reinterpret_cast<void*>(static_cast<std::uintptr_t>(write.address));
            const leonida::value_sink::Landing arena = leonida::value_sink::arena(write.address, &value, write.bytes);
            bool landed = arena == leonida::value_sink::Landing::landed;
            if (landed) bump(counters().writes_arena);
            if (arena == leonida::value_sink::Landing::elsewhere) {
                landed = leonida::kernel_writes::store(target, value, write.bytes);
                if (!landed && leonida::value_sink::title_pages(target, &value, write.bytes)) {
                    landed = true;
                    bump(counters().writes_title_pages);
                }
            }
            if (landed) {
                bump(counters().writes_landed);
                if (write.bytes && write.address <= UINT64_MAX - write.bytes)
                    landed_ranges.push_back(
                        {write.address, value, write.bytes, write.kind == WriteKind::value, group.bare});
                continue;
            }
            bump(counters().writes_failed);
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 4)
                std::fprintf(stderr, "[rt] d3d12_xs: a list's %u-byte write to 0x%llx faulted; it is dropped\n",
                             unsigned(write.bytes), static_cast<unsigned long long>(write.address));
        }
    }

    enum class Reason : std::uint8_t { cycle, present, stalled, lost };

    static const char* reason_text(Reason reason) {
        namespace lvp = leonida::list_value_progress;
        switch (reason) {
        case Reason::cycle: return lvp::reason_text(lvp::Reason::cycle);
        case Reason::present: return lvp::reason_text(lvp::Reason::present);
        case Reason::stalled: return lvp::reason_text(lvp::Reason::stalled);
        default: return "the device is lost";
        }
    }

    // A memory gate's waits compare true. Called with mutex_ held.
    void note_met_gate(const Gate& gate, Clock::time_point now) {
        bump(counters().gates_met);
        if (logged_met_ < 4 && !gate.waits.empty()) {  // the first few, to show the model at work in a boot log
            ++logged_met_;
            const double ms = std::chrono::duration<double, std::milli>(now - gate.since).count();
            std::fprintf(stderr, "[rt] d3d12_xs: a queue's wait for 0x%llx was met after %.2f ms\n",
                         static_cast<unsigned long long>(gate.waits.front().address), ms);
        }
    }

    // A memory gate goes without its value: counted, logged (the first 32, then every 64th) with the gate, the wait
    // and the reason, and one of its unmet waits watched for whether memory meets it later. Called with mutex_ held.
    void note_released(const Gate& gate, Reason reason, Clock::time_point now) {
        Counters& c = counters();
        bump(c.gates_released);
        bump(reason == Reason::cycle     ? c.released_cycle
             : reason == Reason::present ? c.released_present
             : reason == Reason::stalled ? c.released_stalled
                                         : c.released_lost);
        const double held = std::chrono::duration<double, std::milli>(now - gate.since).count();
        const std::uint64_t n = ++logged_released_;
        bool watched = false;
        for (const Wait& wait : gate.waits) {
            if (met_now(wait)) continue;
            if (!watched && reason != Reason::lost) {
                if (late_.size() >= kMaxLate) late_.erase(late_.begin());
                late_.push_back({wait, now});
                watched = true;
            }
            if (n > 32 && n % 64 != 0) continue;
            std::uint64_t current = 0;
            read_value(wait.address, wait.wide, current);
            std::fprintf(stderr,
                         "[rt] d3d12_xs: released gate %llu of queue %p unmet after %.1f ms: wait for 0x%llx (%u-bit, "
                         "comparison %u, reference 0x%llx, memory 0x%llx); %s (release %llu)\n",
                         static_cast<unsigned long long>(gate.value), static_cast<const void*>(gate.queue.get()), held,
                         static_cast<unsigned long long>(wait.address), wait.wide ? 64u : 32u, wait.comparison,
                         static_cast<unsigned long long>(wait.reference), static_cast<unsigned long long>(current),
                         reason_text(reason), static_cast<unsigned long long>(n));
        }
    }

    // The waits released unmet, watched for kLateWatchMs: met in that time, counted and (the first 16) logged with
    // how long after the release. A measurement only: whether released waits reach across the title's presents.
    // Called with mutex_ held.
    void watch_late() {
        if (late_.empty()) return;
        const auto now = Clock::now();
        for (auto it = late_.begin(); it != late_.end();) {
            if (met_now(it->wait)) {
                bump(counters().met_after_release);
                static std::atomic<unsigned> logged{0};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 16)
                    std::fprintf(stderr, "[rt] d3d12_xs: the wait for 0x%llx released unmet was met %.1f ms after "
                                         "its release\n",
                                 static_cast<unsigned long long>(it->wait.address),
                                 std::chrono::duration<double, std::milli>(now - it->released).count());
                it = late_.erase(it);
            } else if (now - it->released >= std::chrono::milliseconds(kLateWatchMs)) {
                it = late_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // The oldest memory gate still held, for the summary: how long, and for what. Called with mutex_ held.
    void describe_oldest(char* text, std::size_t size) const {
        text[0] = 0;
        for (const Gate& gate : gates_) {
            if (gate.action || gate.waits.empty()) continue;
            const double held = std::chrono::duration<double, std::milli>(Clock::now() - gate.since).count();
            std::snprintf(text, size, "; oldest held gate %llu of queue %p, %.0f ms, for 0x%llx",
                          static_cast<unsigned long long>(gate.value), static_cast<const void*>(gate.queue.get()),
                          held, static_cast<unsigned long long>(gate.waits.front().address));
            return;
        }
    }

    std::mutex mutex_;  // the lists below; never held while a fence is signalled or a write lands
    std::once_flag start_;
    HANDLE wake_ = nullptr;
    HANDLE timer_ = nullptr;
    HANDLE thread_ = nullptr;
    HANDLE releaser_ = nullptr;
    std::atomic<bool> started_{false};
    std::deque<WriteGroup> writes_;
    std::deque<Gate> gates_;
    std::vector<Late> late_;
    bool busy_ = false;               // a pass is landing or handing over what it took off the lists
    unsigned logged_met_ = 0;
    std::uint64_t logged_released_ = 0;
    std::uint64_t last_progress_ms_ = 0;             // guarded by mutex_: latest tick progress was observed
    Clock::time_point last_progress_at_{};           // guarded by mutex_: high-res QPC progress timestamp
    Clock::time_point last_lost_check_{};            // pump thread only (mutex_): throttled device-loss poll timestamp
    std::atomic<std::uint64_t> presents_{0};       // the title's PresentX calls so far
    std::atomic<std::uint64_t> title_call_ms_{0};  // GetTickCount64 at the start or end of its latest queue call
    std::atomic<unsigned> title_calls_{0};         // title ExecuteCommandLists calls in progress
    Clock::time_point next_summary_ = Clock::now() + std::chrono::seconds(10);  // the pump thread's only
    std::mutex release_mutex_;        // releases_ and releasing_
    std::condition_variable release_ready_;
    std::deque<Release> releases_;
    bool releasing_ = false;
    std::atomic<std::size_t> pending_releases_{0};  // queued + active releases, read lock-free in take_open()
    std::atomic<std::uint64_t> signal_since_ms_{0};  // GetTickCount64 when the releaser's current Signal began, or 0
    std::atomic<std::uint64_t> signal_value_{0};
    std::atomic<DWORD> releaser_tid_{0};
    bool stall_logged_ = false;  // the pump thread's only
    std::mutex settle_mutex_;          // the caller's-thread settling without threads (start_or_settle)
    std::atomic<bool> exiting_{false};  // stop() ran
    std::atomic<bool> stop_{false};    // the threads end
};

// What a console list set since its last Reset, so the next part of a list cut at a wait starts with it: a D3D12
// list starts from defaults, and a draw after the wait would otherwise run without the pipeline, root arguments,
// targets or viewports the title set before the wait. Every value is what the real list received (already translated
// by the proxy: real heaps, device addresses, layer descriptor handles). A bundle's state is kept too: what it sets
// stays set in the list that executes it (inherit).
// shortcut: render targets are set again from their descriptor handles, so a descriptor the title rewrote since it
// set the targets names the new view, not the one set.
class ListState {
public:
    enum RootKind : std::uint8_t { kNone, kTable, kCbv, kSrv, kUav };

    ListState() = default;
    ListState(const ListState&) = delete;
    ListState& operator=(const ListState&) = delete;

    void clear() {
        set_ = 0;
        depth_bounds_[0] = 0.0f;
        depth_bounds_[1] = 1.0f;
        sample_mask_ = ~std::uint64_t{0};
        sample_mask_after_pipeline_ = false;
        viewport_count_ = scissor_count_ = heap_count_ = 0;
        vb_mask_ = so_mask_ = 0;
        for (Side& side : sides_) side.clear();
    }

    void pipeline(std::uint64_t pso) {
        pso_ = pso;
        set_ |= kPipeline;
        sample_mask_after_pipeline_ = false;
    }
    void topology(std::uint64_t topology) {
        topology_ = topology;
        set_ |= kTopology;
    }
    void stencil_ref(std::uint64_t ref) {
        stencil_ = ref;
        set_ |= kStencil;
    }
    void blend_factor(const FLOAT* factor) {
        set_ |= kBlend;
        blend_null_ = !factor;
        if (factor) std::memcpy(blend_, factor, sizeof(blend_));
    }
    void depth_bounds(FLOAT min, FLOAT max) {
        depth_bounds_[0] = min;
        depth_bounds_[1] = max;
        set_ |= kDepthBounds;
    }
    void sample_mask(std::uint64_t mask) {
        sample_mask_ = mask;
        set_ |= kSampleMask;
        sample_mask_after_pipeline_ = true;
    }
    void viewports(UINT count, const D3D12_VIEWPORT* viewports) {
        viewport_count_ = viewports ? (std::min)(count, UINT(kMaxViewports)) : 0;
        if (viewport_count_) std::memcpy(viewports_, viewports, viewport_count_ * sizeof(D3D12_VIEWPORT));
    }
    void scissors(UINT count, const D3D12_RECT* rects) {
        scissor_count_ = rects ? (std::min)(count, UINT(kMaxViewports)) : 0;
        if (scissor_count_) std::memcpy(scissors_, rects, scissor_count_ * sizeof(D3D12_RECT));
    }
    void heaps(UINT count, const std::uint64_t* real_heaps) {
        heap_count_ = real_heaps ? (std::min)(count, 2u) : 0;
        for (UINT i = 0; i < heap_count_; ++i) heaps_[i] = reinterpret_cast<ID3D12DescriptorHeap*>(real_heaps[i]);
    }
    // A different root signature leaves the side's arguments undefined (D3D12): they are forgotten.
    void root_signature(bool graphics, std::uint64_t signature) {
        Side& side = sides_[graphics];
        if (!side.signature_set || side.signature != signature) side.clear();
        side.signature_set = true;
        side.signature = signature;
    }
    void root_arg(bool graphics, UINT index, RootKind kind, std::uint64_t value) {
        if (index >= kMaxRootArgs) return;
        Side& side = sides_[graphics];
        side.kinds[index] = kind;
        side.values[index] = value;
        side.arg_mask |= std::uint64_t{1} << index;
    }
    // A root signature holds at most 64 DWORDs, so no constant sits at an offset of 64 or more.
    void root_constants(bool graphics, UINT index, UINT count, const std::uint32_t* values, UINT offset) {
        if (!values || index >= kMaxRootArgs || offset >= kMaxConstants) return;
        count = (std::min)(count, kMaxConstants - offset);
        if (!count) return;
        Side& side = sides_[graphics];
        std::unique_ptr<std::uint32_t[]>& row = side.constants[index];
        if (!row) row.reset(new (std::nothrow) std::uint32_t[kMaxConstants]);
        if (!row) return;
        std::memcpy(row.get() + offset, values, count * sizeof(std::uint32_t));
        side.constant_mask[index] |= (count == 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << count) - 1)) << offset;
        side.constant_params |= std::uint64_t{1} << index;
    }
    void index_buffer(const D3D12_INDEX_BUFFER_VIEW* view) {
        set_ |= kIndexBuffer;
        ib_null_ = !view;
        if (view) ib_ = *view;
    }
    void vertex_buffers(UINT start, UINT count, const D3D12_VERTEX_BUFFER_VIEW* views) {
        for (UINT i = 0; i < count && start + i < kMaxVertexBuffers; ++i) {
            vbs_[start + i] = views ? views[i] : D3D12_VERTEX_BUFFER_VIEW{};
            vb_mask_ |= 1u << (start + i);
        }
    }
    void so_targets(UINT start, UINT count, const D3D12_STREAM_OUTPUT_BUFFER_VIEW* views) {
        for (UINT i = 0; i < count && start + i < kMaxSoTargets; ++i) {
            so_[start + i] = views ? views[i] : D3D12_STREAM_OUTPUT_BUFFER_VIEW{};
            so_mask_ |= 1u << (start + i);
        }
    }
    void render_targets(UINT count, const D3D12_CPU_DESCRIPTOR_HANDLE* rtvs, BOOL single,
                        const D3D12_CPU_DESCRIPTOR_HANDLE* dsv) {
        set_ |= kTargets;
        rt_single_ = single;
        rt_count_ = rtvs ? (std::min)(count, UINT(D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT)) : 0;
        const UINT handles = rt_single_ ? (rt_count_ ? 1u : 0u) : rt_count_;
        for (UINT i = 0; i < handles; ++i) rtvs_[i] = rtvs[i];
        rt_has_dsv_ = dsv != nullptr;
        if (dsv) dsv_ = *dsv;
    }
    void predication(std::uint64_t resource, std::uint64_t offset, std::uint64_t operation) {
        set_ |= kPredication;
        predication_[0] = resource;
        predication_[1] = offset;
        predication_[2] = operation;
    }

    // ExecuteBundle: what the bundle set stays set in this list afterwards (its pipeline, topology, blend factor,
    // stencil reference, input buffers, root signatures and root arguments; a bundle starts with this list's
    // descriptor heaps and cannot set targets, viewports, stream output or predication). A bundle that sets no root
    // signature works on this list's, whose arguments it changes.
    void inherit(const ListState& bundle) {
        if ((bundle.set_ & kSampleMask) && !bundle.sample_mask_after_pipeline_) sample_mask(bundle.sample_mask_);
        if (bundle.set_ & kPipeline) pipeline(bundle.pso_);
        if ((bundle.set_ & kSampleMask) && bundle.sample_mask_after_pipeline_) sample_mask(bundle.sample_mask_);
        if (bundle.set_ & kTopology) topology(bundle.topology_);
        if (bundle.set_ & kStencil) stencil_ref(bundle.stencil_);
        if (bundle.set_ & kBlend) blend_factor(bundle.blend_null_ ? nullptr : bundle.blend_);
        if (bundle.set_ & kDepthBounds) depth_bounds(bundle.depth_bounds_[0], bundle.depth_bounds_[1]);
        if (bundle.set_ & kIndexBuffer) index_buffer(bundle.ib_null_ ? nullptr : &bundle.ib_);
        for (UINT i = 0; i < kMaxVertexBuffers; ++i)
            if (bundle.vb_mask_ >> i & 1) vertex_buffers(i, 1, &bundle.vbs_[i]);
        for (int graphics = 0; graphics < 2; ++graphics) {
            const Side& from = bundle.sides_[graphics];
            if (from.signature_set) root_signature(graphics, from.signature);
            for (UINT index = 0; index < kMaxRootArgs; ++index)
                if (from.arg_mask >> index & 1)
                    root_arg(graphics, index, static_cast<RootKind>(from.kinds[index]), from.values[index]);
            for (UINT index = 0; index < kMaxRootArgs; ++index) {
                const std::uint64_t mask = from.constant_mask[index];
                if (!(from.constant_params >> index & 1) || !mask) continue;
                for (UINT offset = 0; offset < kMaxConstants; ++offset)
                    if (mask >> offset & 1) root_constants(graphics, index, 1, &from.constants[index][offset], offset);
            }
        }
    }

    // Sets everything recorded on `list`, a list fresh from Reset: heaps and root signatures before the arguments
    // that depend on them.
    void replay(ID3D12GraphicsCommandList* list,
                void (*replay_sample_mask)(ID3D12GraphicsCommandList*, std::uint64_t) = nullptr) const {
        if (heap_count_) list->SetDescriptorHeaps(heap_count_, heaps_);
        for (int graphics = 0; graphics < 2; ++graphics) {
            const Side& side = sides_[graphics];
            if (side.signature_set) {
                auto* signature = reinterpret_cast<ID3D12RootSignature*>(side.signature);
                graphics ? list->SetGraphicsRootSignature(signature) : list->SetComputeRootSignature(signature);
            }
            for (UINT index = 0; index < kMaxRootArgs; ++index) {
                if (!(side.arg_mask >> index & 1)) continue;
                const std::uint64_t value = side.values[index];
                switch (side.kinds[index]) {
                case kTable:
                    graphics ? list->SetGraphicsRootDescriptorTable(index, D3D12_GPU_DESCRIPTOR_HANDLE{value})
                             : list->SetComputeRootDescriptorTable(index, D3D12_GPU_DESCRIPTOR_HANDLE{value});
                    break;
                case kCbv:
                    graphics ? list->SetGraphicsRootConstantBufferView(index, value)
                             : list->SetComputeRootConstantBufferView(index, value);
                    break;
                case kSrv:
                    graphics ? list->SetGraphicsRootShaderResourceView(index, value)
                             : list->SetComputeRootShaderResourceView(index, value);
                    break;
                case kUav:
                    graphics ? list->SetGraphicsRootUnorderedAccessView(index, value)
                             : list->SetComputeRootUnorderedAccessView(index, value);
                    break;
                default:
                    break;
                }
            }
            // Each run of constants set in one call (one constant: the single setter).
            for (UINT index = 0; index < kMaxRootArgs; ++index) {
                const std::uint64_t mask = side.constant_mask[index];
                if (!(side.constant_params >> index & 1) || !mask) continue;
                const std::uint32_t* row = side.constants[index].get();
                for (UINT offset = 0; offset < kMaxConstants;) {
                    if (!(mask >> offset & 1)) {
                        ++offset;
                        continue;
                    }
                    UINT end = offset + 1;
                    while (end < kMaxConstants && (mask >> end & 1)) ++end;
                    if (end - offset == 1) {
                        graphics ? list->SetGraphicsRoot32BitConstant(index, row[offset], offset)
                                 : list->SetComputeRoot32BitConstant(index, row[offset], offset);
                    } else {
                        graphics ? list->SetGraphicsRoot32BitConstants(index, end - offset, row + offset, offset)
                                 : list->SetComputeRoot32BitConstants(index, end - offset, row + offset, offset);
                    }
                    offset = end;
                }
            }
        }
        if ((set_ & kSampleMask) && !sample_mask_after_pipeline_ && replay_sample_mask)
            replay_sample_mask(list, sample_mask_);
        if (set_ & kPipeline) list->SetPipelineState(reinterpret_cast<ID3D12PipelineState*>(pso_));
        if ((set_ & kSampleMask) && sample_mask_after_pipeline_ && replay_sample_mask)
            replay_sample_mask(list, sample_mask_);
        if (set_ & kTopology) list->IASetPrimitiveTopology(static_cast<D3D12_PRIMITIVE_TOPOLOGY>(topology_));
        if (viewport_count_) list->RSSetViewports(viewport_count_, viewports_);
        if (scissor_count_) list->RSSetScissorRects(scissor_count_, scissors_);
        if (set_ & kBlend) list->OMSetBlendFactor(blend_null_ ? nullptr : blend_);
        if (set_ & kStencil) list->OMSetStencilRef(static_cast<UINT>(stencil_));
        if (set_ & kDepthBounds) {
            ID3D12GraphicsCommandList1* list1 = nullptr;
            if (SUCCEEDED(list->QueryInterface(__uuidof(ID3D12GraphicsCommandList1),
                                               reinterpret_cast<void**>(&list1))) && list1) {
                list1->OMSetDepthBounds(depth_bounds_[0], depth_bounds_[1]);
                list1->Release();
            }
        }
        if (set_ & kIndexBuffer) list->IASetIndexBuffer(ib_null_ ? nullptr : &ib_);
        for (UINT i = 0; i < kMaxVertexBuffers; ++i)
            if (vb_mask_ >> i & 1) list->IASetVertexBuffers(i, 1, &vbs_[i]);
        for (UINT i = 0; i < kMaxSoTargets; ++i)
            if (so_mask_ >> i & 1) list->SOSetTargets(i, 1, &so_[i]);
        if (set_ & kTargets)
            list->OMSetRenderTargets(rt_count_, rt_count_ ? rtvs_ : nullptr, rt_single_,
                                     rt_has_dsv_ ? &dsv_ : nullptr);
        if (set_ & kPredication)
            list->SetPredication(reinterpret_cast<ID3D12Resource*>(predication_[0]), predication_[1],
                                 static_cast<D3D12_PREDICATION_OP>(predication_[2]));
    }

private:
    static constexpr UINT kMaxViewports = D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE;
    static constexpr UINT kMaxRootArgs = 64;
    static constexpr UINT kMaxConstants = 64;  // DWORDs of one root parameter
    static constexpr UINT kMaxVertexBuffers = 32;
    static constexpr UINT kMaxSoTargets = 4;
    enum : std::uint32_t {
        kPipeline = 1, kTopology = 2, kStencil = 4, kBlend = 8, kIndexBuffer = 16, kTargets = 32, kPredication = 64,
        kDepthBounds = 128, kSampleMask = 256,
    };
    struct Side {
        bool signature_set = false;
        std::uint64_t signature = 0;
        std::uint64_t arg_mask = 0;
        std::uint64_t values[kMaxRootArgs];
        std::uint8_t kinds[kMaxRootArgs];
        // Root constants by parameter and offset: a row of 64 DWORDs per parameter, made at its first constant and
        // kept across Resets; `constant_mask` says which DWORDs of it are set.
        std::uint64_t constant_params = 0;
        std::uint64_t constant_mask[kMaxRootArgs] = {};
        std::unique_ptr<std::uint32_t[]> constants[kMaxRootArgs];
        void clear() {
            signature_set = false;
            arg_mask = 0;
            for (UINT index = 0; index < kMaxRootArgs; ++index)
                if (constant_params >> index & 1) constant_mask[index] = 0;
            constant_params = 0;
        }
    };

    std::uint32_t set_ = 0;
    std::uint64_t pso_ = 0, topology_ = 0, stencil_ = 0;
    FLOAT blend_[4] = {};
    FLOAT depth_bounds_[2] = {0.0f, 1.0f};
    std::uint64_t sample_mask_ = ~std::uint64_t{0};
    bool sample_mask_after_pipeline_ = false;
    bool blend_null_ = false, ib_null_ = false, rt_has_dsv_ = false;
    BOOL rt_single_ = FALSE;
    UINT viewport_count_ = 0, scissor_count_ = 0, heap_count_ = 0, rt_count_ = 0;
    D3D12_VIEWPORT viewports_[kMaxViewports];
    D3D12_RECT scissors_[kMaxViewports];
    ID3D12DescriptorHeap* heaps_[2] = {};
    Side sides_[2];
    D3D12_INDEX_BUFFER_VIEW ib_{};
    std::uint32_t vb_mask_ = 0, so_mask_ = 0;
    D3D12_VERTEX_BUFFER_VIEW vbs_[kMaxVertexBuffers];
    D3D12_STREAM_OUTPUT_BUFFER_VIEW so_[kMaxSoTargets];
    D3D12_CPU_DESCRIPTOR_HANDLE rtvs_[D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT] = {};
    D3D12_CPU_DESCRIPTOR_HANDLE dsv_{};
    std::uint64_t predication_[3] = {};
};

}  // namespace rt::d3d12_xs::list_values
