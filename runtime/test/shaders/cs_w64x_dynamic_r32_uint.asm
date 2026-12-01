; group: 8,8,1
; rsrc2: 0x8894
; mattr: +wavefrontsize64,-wavefrontsize32
; A dynamic R32_UINT V# at the address in s5 describes one packed word.
; Read it by group index and copy its full 32 bits to every lane's output.
s_mov_b32 s18, s5
s_mov_b32 s19, 0
s_load_dwordx4 s[24:27], s[18:19], 0
s_waitcnt lgkmcnt(0)
v_mov_b32_e32 v2, s10
buffer_load_format_x v2, v2, s[24:27], 0 idxen
s_waitcnt vmcnt(0)
v_lshlrev_b32_e32 v3, 3, v1
v_or_b32_e32 v3, v0, v3
v_lshlrev_b32_e32 v3, 2, v3
buffer_store_dword v2, v3, s[0:3], 0 offen
s_endpgm
