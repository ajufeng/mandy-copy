; Hand-written PS fixture for DB_SHADER_CONTROL bit 12 EarlyFragmentTests (FIX 9b-2, no game data).
; Exports color to mrt0 without writing depth/stencil.
v_mov_b32_e32 v0, 1.0
exp mrt0 v0, v0, v0, v0 done vm
s_endpgm
