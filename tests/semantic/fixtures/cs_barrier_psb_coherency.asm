; Intra-workgroup s_barrier coherency with plain PhysicalStorageBuffer writes and reads (no glc/dlc).
; s[0:3] is a runtime V# buffer descriptor. Lanes write via buffer_store_dword, synchronize with s_barrier,
; and read back via buffer_load_dword and wide s_buffer_load_dwordx4 (exercising %sbuf_slow_* helpers too).
	v_lshlrev_b32_e32 v1, 2, v0
	buffer_store_dword v0, v1, s[0:3], 0 offen
	s_waitcnt vmcnt(0)
	s_barrier
	v_xor_b32_e32 v2, 64, v0
	v_lshlrev_b32_e32 v3, 2, v2
	buffer_load_dword v4, v3, s[0:3], 0 offen
	s_buffer_load_dwordx4 s[4:7], s[0:3], 0x0
	s_waitcnt vmcnt(0) lgkmcnt(0)
	v_add_nc_u32_e32 v4, s4, v4
	buffer_store_dword v4, v1, s[0:3], 0 offen
	s_endpgm
