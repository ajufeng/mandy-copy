; Hand-written CS fixture for unconditional dynamic LDS OOB bounds (FIX 9b-1, no game data).
; Non-power-of-two RSRC2.LDS_SIZE = 3 units (1536 bytes = 384 dwords).
; Zero static offset: modifiers exceed the allocation, so bounds checking MUST be unconditional.
; Lane 0 writes sentinels to slot 0 (byte 0) and last slot 383 (byte 1532), then performs dynamic
; OOB writes/atomics at byte 1536 (first OOB dword) and byte 2048 (old Po2 wrap alias of slot 0),
; plus dynamic OOB reads at bytes 1536 and 2048, and stores results to output buffer s[0:3].
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v2, 0x11223344
ds_write_b32 v1, v2
v_mov_b32_e32 v3, 1532
v_mov_b32_e32 v4, 0x55667788
ds_write_b32 v3, v4
s_waitcnt lgkmcnt(0)
v_mov_b32_e32 v5, 1536
v_mov_b32_e32 v6, 0xbad00001
ds_write_b32 v5, v6
v_mov_b32_e32 v7, 2048
v_mov_b32_e32 v8, 0xbad00002
ds_write_b32 v7, v8
v_mov_b32_e32 v9, 1
ds_add_rtn_u32 v10, v7, v9
s_waitcnt lgkmcnt(0)
v_mov_b32_e32 v11, 0xdead0001
v_mov_b32_e32 v12, 0xdead0002
v_mov_b32_e32 v13, 0xdead0003
v_mov_b32_e32 v14, 0xdead0004
ds_read_b32 v11, v1
ds_read_b32 v12, v3
ds_read_b32 v13, v5
ds_read_b32 v14, v7
s_waitcnt lgkmcnt(0)
v_mov_b32_e32 v20, 0
buffer_store_dword v11, v20, s[0:3], 0 offen
v_mov_b32_e32 v20, 4
buffer_store_dword v12, v20, s[0:3], 0 offen
v_mov_b32_e32 v20, 8
buffer_store_dword v13, v20, s[0:3], 0 offen
v_mov_b32_e32 v20, 12
buffer_store_dword v14, v20, s[0:3], 0 offen
v_mov_b32_e32 v20, 16
buffer_store_dword v10, v20, s[0:3], 0 offen
s_endpgm
