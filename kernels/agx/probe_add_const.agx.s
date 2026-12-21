; Standalone G16 AGX symbolic assembly: probe_add_const (122 B)
; Computes out[tid] = in[tid] + 1.0f for tid < params.count
; Buffers: buf0 = in (f32*), buf1 = out (f32*), buf2 = DispatchParams (u6 = count)

_agc.main.constant_program:
    uniform_load slot=0x07, len=2
    wait 0x60
    stop

    .align 0x40

_agc.main:
    get_sr r0, sr_tid.x
    icmp u6, r0
    if_exec 1
    device_load.f32 r1, [buf0 + tid], b2=0x44
    wait 0x46
    fadd r1, r1, 1.0f
    device_store.f32 [buf1 + tid], r1
    wait 0x11
    pop_exec 1
    stop
