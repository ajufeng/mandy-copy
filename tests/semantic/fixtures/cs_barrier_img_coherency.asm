; Intra-workgroup s_barrier coherency with storage image writes and reads (no glc).
; Partial dmask:0x9 image_store emits both OpImageRead and OpImageWrite on storage views;
; s_barrier between two storage-image operations must promote the module to VulkanMemoryModel
; with NonPrivateTexel and 0x6948 control barrier semantics.
	v_mov_b32_e32 v1, 0
	v_mov_b32_e32 v2, 0x3f800000
	v_mov_b32_e32 v3, 0x3f800000
	image_store v[2:3], v[0:1], s[8:15] dmask:0x9 dim:SQ_RSRC_IMG_2D unorm
	s_waitcnt vmcnt(0)
	s_barrier
	v_xor_b32_e32 v4, 64, v0
	v_mov_b32_e32 v5, 0
	image_store v[2:3], v[4:5], s[8:15] dmask:0x9 dim:SQ_RSRC_IMG_2D unorm
	s_endpgm
