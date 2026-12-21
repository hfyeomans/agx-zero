; Standalone G16 AGX symbolic assembly: vec_add (136 B)
; Computes c[tid] = a[tid] + b[tid] for tid < params.count
; Buffers: buf0 = a (f32*), buf1 = b (f32*), buf2 = c (f32*), buf3 = DispatchParams (u8 = count)

_agc.main.constant_program:
    uniform_load slot=0x07, len=2
    wait 0x60
    stop

    .align 0x40

_agc.main:
    get_sr r0, sr_tid.x
    icmp u8, r0
    if_exec 1
    device_load.f32 r1, [buf0 + tid], b2=0x54
    wait 0x46
    device_load.f32 r2, [buf1 + tid], b2=0x44
    wait 0x46
    fadd r1, r1, r2
    device_store.f32 [buf2 + tid], r1
    wait 0x11
    pop_exec 1
    stop
