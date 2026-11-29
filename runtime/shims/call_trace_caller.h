// RT_CALLER(): the address a shim was called from, also when the import call trace (call_trace.h) put its wrap frame
// between the title and the shim.
//
// A shim that classifies its caller (xmem.cpp compares the caller's exact RVA, the file shims and the XApu/XDsp
// shims name it in their notes) must not read _ReturnAddress() directly: with LEONIDA_CALL_TRACE set the shim is
// called by the wrap stub, whose call to the target returns to one fixed address (g_wrap_ret), and the title's own
// return address sits 0x140 bytes above the shim's return-address slot (the stub's 0x138 frame plus the slot).
// tests/test_call_trace_rules.py rejects a raw _ReturnAddress() under runtime/shims and runtime/src outside this file
// and the two D3D12 COM files.
//
// With the trace off g_wrap_ret is null and RT_CALLER() is _ReturnAddress(). Header-only and light so every shim
// source can include it.
#pragma once

#include <intrin.h>

namespace rt::call_trace {

// Set once by call_trace.h before any thunk exists, never changed afterwards. A constant-initialised inline variable:
// it exists before any code runs, on every thread.
inline void* g_wrap_ret = nullptr;

// `ra` is the shim's own return address, `aora` the address of the slot that holds it.
__forceinline void* real_caller(void* ra, void* aora) noexcept {
    if (ra != nullptr && ra == g_wrap_ret) return *reinterpret_cast<void**>(static_cast<char*>(aora) + 0x140);
    return ra;
}

}  // namespace rt::call_trace

#define RT_CALLER() ::rt::call_trace::real_caller(_ReturnAddress(), _AddressOfReturnAddress())
