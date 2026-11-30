//! Clean-room unit tests for contiguous `SparseBatch::push_bind` coalescing.

use ash::vk::{self, Handle};
use vk_memory::{PAGE_SIZE, PhysFrameId};
use vk_scheduler::{SparseBatch, SparseBindOp};

#[test]
fn sparse_batch_coalesces_contiguous_binds_and_splits_gaps() {
    let mut batch = SparseBatch::new();
    let buf0 = vk::Buffer::from_raw(100);
    let buf1 = vk::Buffer::from_raw(200);
    let mem0 = vk::DeviceMemory::from_raw(300);
    let mem1 = vk::DeviceMemory::from_raw(400);

    // 3 contiguous 64 KiB pages on (buf0, mem0) -> coalesced into 1 op of 3 * PAGE_SIZE.
    batch.push_bind(buf0, 0, PAGE_SIZE, mem0, 0, Some(PhysFrameId(1)));
    batch.push_bind(buf0, PAGE_SIZE, PAGE_SIZE, mem0, PAGE_SIZE, Some(PhysFrameId(2)));
    batch.push_bind(
        buf0,
        2 * PAGE_SIZE,
        PAGE_SIZE,
        mem0,
        2 * PAGE_SIZE,
        Some(PhysFrameId(3)),
    );
    assert_eq!(batch.ops.len(), 1);
    match batch.ops[0] {
        SparseBindOp::Bind {
            buffer,
            resource_offset,
            size,
            memory,
            memory_offset,
            ..
        } => {
            assert_eq!(buffer, buf0);
            assert_eq!(resource_offset, 0);
            assert_eq!(size, 3 * PAGE_SIZE);
            assert_eq!(memory, mem0);
            assert_eq!(memory_offset, 0);
        }
        _ => panic!("expected Bind op"),
    }

    // Gap in memory_offset -> splits into a new op.
    batch.push_bind(
        buf0,
        3 * PAGE_SIZE,
        PAGE_SIZE,
        mem0,
        10 * PAGE_SIZE,
        Some(PhysFrameId(4)),
    );
    // Different VkDeviceMemory -> splits.
    batch.push_bind(
        buf0,
        4 * PAGE_SIZE,
        PAGE_SIZE,
        mem1,
        0,
        Some(PhysFrameId(5)),
    );
    // Different VkBuffer -> splits.
    batch.push_bind(
        buf1,
        0,
        PAGE_SIZE,
        mem1,
        PAGE_SIZE,
        Some(PhysFrameId(6)),
    );
    assert_eq!(batch.ops.len(), 4);
    // Coalesced frames (2, 3) are preserved in `affected_frames` while the 4 remaining ops carry
    // their own `frame_id`s (1, 4, 5, 6), preserving all 6 affected frames.
    assert_eq!(batch.affected_frames.as_slice(), &[PhysFrameId(2), PhysFrameId(3)]);
    let op_frames: Vec<_> = batch.ops.iter().filter_map(|o| o.frame_id()).collect();
    assert_eq!(
        op_frames,
        vec![PhysFrameId(1), PhysFrameId(4), PhysFrameId(5), PhysFrameId(6)]
    );
}
