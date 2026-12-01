; Hand-written MS fixture for unconditional dynamic LDS OOB bounds (FIX 9b-1, no game data).
; Non-power-of-two PSV0 GroupSharedBytesUsed = 3072 bytes (768 dwords).
; Thread 0 writes sentinel 0x42000000 (32.0f) to LDS slot 0 and 0x42800000 (64.0f) to last slot 767 (byte 3068),
; then attempts dynamic OOB writes at byte 3072 (first OOB dword) and byte 4096 (old 1024-dword Po2 wrap alias
; of slot 0). Reads back slot 0, slot 767, byte 3072 (OOB -> 0), byte 4096 (OOB -> 0) and exports them as
; vertex 0 position (x, y, z, w).
s_mov_b64 exec, -1
s_mov_b32 m0, 0x00001001
s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v2, 0x42000000
ds_write_b32 v1, v2
v_mov_b32_e32 v3, 3068
v_mov_b32_e32 v4, 0x42800000
ds_write_b32 v3, v4
s_waitcnt lgkmcnt(0)
v_mov_b32_e32 v5, 3072
v_mov_b32_e32 v6, 0x3f800000
ds_write_b32 v5, v6
v_mov_b32_e32 v7, 4096
v_mov_b32_e32 v8, 0xbf800000
ds_write_b32 v7, v8
s_waitcnt lgkmcnt(0)
v_mov_b32_e32 v10, 0xdead0001
v_mov_b32_e32 v11, 0xdead0002
v_mov_b32_e32 v12, 0xdead0003
v_mov_b32_e32 v13, 0xdead0004
ds_read_b32 v10, v1
ds_read_b32 v11, v3
ds_read_b32 v12, v5
ds_read_b32 v13, v7
s_waitcnt lgkmcnt(0)
exp pos0 v10, v11, v12, v13 done
v_mov_b32_e32 v14, 0
exp prim v14, off, off, off done
s_endpgm
