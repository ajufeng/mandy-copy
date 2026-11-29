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

## Private finding for the coordinator

The RX 6800 reproducibly fails the staged descriptor regression at d3d12/crates/leonida-gpu/src/descriptor/host.rs:6558. The test compares 32 raw bytes through opaque CPU descriptor handles. A synthetic buffer readback through the copied view would directly exercise the operation. No game files are needed. The isolated test used Windows 11 and driver 32.0.21030.2001. The full workspace also reports the legacy multiply-add emitter assertion and the source-file size policy failure listed in REPORT.md.
