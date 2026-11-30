; Hand-written PS fixture for DB_SHADER_CONTROL bit 12 with depth export (FIX 9b-2, no game data).
; Exports depth via exp mrtz (DepthReplacing), so EarlyFragmentTests must NOT be emitted.
v_mov_b32_e32 v0, 0.5
exp mrtz v0, off, off, off done vm
s_endpgm
