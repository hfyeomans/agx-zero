; Milestone A: Brand-new standalone G16 AGX kernel assembled from byte 0 through stop.
; Computes out[tid] = (((in[tid] + 10.0f) * 2.0f) * 0.5f) + 7.5f + 5.0f = in[tid] + 22.5f
; with a symbolic early-exit branch (jmp_exec_none exit) resolved by two-pass assembly.
; Note: 22.5f is outside the 7-bit mini-float range [-11..4] (max 15.0f), proving multi-op execution.
; Carrier: build/phase3/p_loop_add.metallib (180 B __TEXT,__text; probe_add_const pipeline key).

_agc.main.constant_program:
    uniform_load slot=0x07, len=2
    wait 0x60
    stop

    .align 0x40

_agc.main:
    get_sr r0, sr_tid.x
    icmp u6, r0
    if_exec 1
    jmp_exec_none exit
    device_load.f32 r1, [buf0 + tid], b2=0x44
    wait 0x46
    fadd.keep r1, r1, 10.0f
    fmul.keep r1, r1, 2.0f
    fmul.keep r1, r1, 0.5f
    fadd.keep r1, r1, 7.5f
    fadd.nolast r1, r1, 5.0f
    device_store.f32 [buf1 + tid], r1
    wait 0x11

exit:
    pop_exec 1
    stop
