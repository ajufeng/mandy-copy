; Three proven numeric results and a maximum whose two operands may both be NaN.
v_mov_b32_e32 v4, s0
v_mov_b32_e32 v5, s1
v_mov_b32_e32 v8, 1.0
v_mov_b32_e32 v9, 2.0
v_max_f32_e64 v0, v4, v5 clamp
v_min_f32_e32 v1, 1.0, v4
v_max_f32_e32 v2, 1.0, v5
v_max_f32_e32 v3, v4, v5
v_cmp_u_f32_e32 vcc_lo, 0, v0
v_cndmask_b32_e32 v0, v8, v9, vcc_lo
v_cmp_u_f32_e32 vcc_lo, 0, v1
v_cndmask_b32_e32 v1, v8, v9, vcc_lo
v_cmp_u_f32_e32 vcc_lo, 0, v2
v_cndmask_b32_e32 v2, v8, v9, vcc_lo
v_cmp_u_f32_e32 vcc_lo, 0, v3
v_cndmask_b32_e32 v3, v8, v9, vcc_lo
exp mrt0 v0, v1, v2, v3 done vm
s_endpgm
