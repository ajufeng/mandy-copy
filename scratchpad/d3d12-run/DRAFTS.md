# Upstream drafts

## Series X submission buffer reuse

**Suggested claim comment, unpublished**

I would like to take the Series X launcher default for LEONIDA_BATCH_KEPT. I measured the existing renderer path on an RX 6800 in four paired outdoor tests. Please assign an item ID for the launcher change.

**Proposed PR title**

Enable submission buffer reuse by default for Series X launches

**Proposed PR text**

The runtime already supports reusing a submission's buffers and gathered ranges. This change enables that path when the launcher selects Series X. It honors saved settings and explicit overrides. The original implementation credits trustno1-coder/VIctory-NVIDIA commit 19720fe.

On Windows 11 with a Radeon RX 6800, driver 32.0.21030.2001, four paired 62-second outdoor measurements averaged 17.520 fps with reuse disabled and 17.848 fps with it enabled. The median frame interval fell from 53.28 to 52.29 ms. The 95th percentile was essentially unchanged. The test used the same camera and stock Series X dynamic resolution with frame generation off. Four launcher regression tests passed with a synthetic fixture. The local measured commit is d2192cdc2.

The coordination item ID is pending. The storage guard is a separate host-specific tool. No claim, comment or pull request was posted.

## Incremental descriptor heap buffer ranges

**Suggested claim comment, unpublished**

I would like to take incremental range collection for buffers referenced by the D3D12 descriptor heap. The current proposal is a fixed opt-in. It reduces generated CPU submission time on a workload sized from a Series X bridge trace. Please assign the renderer item before a PR is opened.

**Proposed PR title**

Maintain the covered range of each heap buffer as its views change

**Proposed PR text**

The deferred heap pass now has an optional index of live slots by buffer. Removing the last known endpoint rescans the affected buffer. It keeps each buffer's refresh and respects both a fixed legacy override and an existing diagnostic A/B run. LEONIDA_INDEX_HEAP_SPANS=1 selects the index at process startup.

On Windows 11 with an RX 6800, driver 32.0.21030.2001, an offline CPU fixture exercised 236,000 generated slot records and 4,400 distinct shadow buffers. It timed range collection and 30 refresh submissions in each backend's own order. Across eight fresh process pairs, the medians were 34.605 and 26.845 ms, with a median paired saving of 8.540 ms and seven pairs faster. A losing pair and slower downstream refreshes are documented in REPORT.md. The standalone range collector won all 80 pairs in each of three workloads. Tests cover changing owners and bounds, heap rotation and resets, recovery under shared merge-budget pressure, and fixed mode selection. No gameplay FPS figure is available for this change.

A matched bridge run remains outstanding. No claim or PR has been posted. The separate landing-history work already belongs to upstream PR 2569.

## Private finding for the coordinator

The RX 6800 reproducibly fails the staged descriptor regression at d3d12/crates/leonida-gpu/src/descriptor/host.rs:6558. The test compares 32 raw bytes through opaque CPU descriptor handles. A synthetic buffer readback through the copied view would directly exercise the operation. No game files are needed. The isolated test used Windows 11 and driver 32.0.21030.2001. The full workspace also reports the legacy multiply-add emitter assertion and the source-file size policy failure listed in REPORT.md.
