; Round-trip a tile beyond the 8-bit X range through both readers.
	s_mov_b32 s12, 89
	s_lshl_b32 s12, s12, 9
	s_or_b32 s12, s12, 319
	s_or_b32 s12, s12, 0xa55a0000
	s_bfe_u32 s13, s12, 0x00090000
	s_bfe_u32 s14, s12, 0x00070009
	v_mov_b32 v0, s13
	v_mov_b32 v1, s14
	v_mov_b32 v2, s12
	v_bfe_u32 v3, v2, 0, 9
	v_bfe_u32 v4, v2, 9, 7
	exp mrt0 v0, v1, v3, v4 done vm
	s_endpgm
