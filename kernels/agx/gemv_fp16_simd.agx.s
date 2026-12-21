; Standalone G16 AGX symbolic assembly: gemv_fp16_simd (474 B)
; 1 SIMDgroup (32 lanes) per row, 64-bit half4 coalesced loads, FP32 accumulation, hardware simd_sum.
; Buffers: buf0 = A (half*), buf1 = x (half*), buf2 = y (half*), buf3 = DispatchParams

_agc.main.constant_program:
    cp_setup 09 27 60 00 00 80
    cp_setup 08 27
    device_load.u32x2 u0, [buf0], b1=0x20, b2=0x44, addr=000000, cache=0140
    wait 0x22
    ushr_bfi r9, raw=00 00 0a 00 f0 10 01 00
    and_mask 8b 01 0e 83 52 02
    stop

    .align 0x40

_agc.main:
    get_sr r0, sr_tid.x
    ushr_bfi r2, raw=03 00 16 00 f0 10 01 00           ; row = tid >> 5
    icmp 0x85, 0x17, 0x0502                           ; row < params.rows
    if_exec 1
    jmp_exec_none exit

    imad64 r5, raw=03 30 10 00 e0 22 08 00            ; row * K (64-bit)
    shl_addr r1, raw=03 14 06 00 f0 10 01 00, b1=0x02
    and_mask 3b 01 2f 9f 10 02                        ; lane = tid & 31
    shl_addr r0, raw=03 14 04 00 f0 11 01 00
    icmp 0x87, 0x13, 0x0502                           ; lane < K4
    shl_addr r1, raw=03 18 04 10 f0 15 09 00
    iadd r0, raw=02 00 00 50 17 04                    ; rowp = A + row*K
    mov_imm.zero r5, tail=000600                      ; acc = 0.0f
    nop.zero
    wait 0x60

    if_exec 1
    jmp_exec_none skip_vec_loop

    mov_imm.zero r8, tail=060100                      ; k = lane
    loop_begin 0x1a

vec_loop:
    device_load.f16x4 r6, [buf0 + idx], b2=0x24, addr=082000
    wait 0x68
    device_load.f16x4 r10, [buf1 + idx], b2=0x44, addr=082000
    wait 0x48
    iadd r8, raw=03 40 40 88 15 04                    ; k += 32
    icmp.ext r8, 0x13, 0x0300, 0x0502                 ; k < K4
    nop.zero
    wait 0x60
    fmul.f16 r14, r6l.f16, r10l.f16
    ffma.f16.hi r6, r6h.f16, r10h.f16, r14
    ffma.f16.compact r6, r7l.f16, r11l.f16
    ffma.f16.hi r6, r7h.f16, r11h.f16, r6
    fadd.compact r5, r5, r6
    while_exec 2
    jmp_exec_any vec_loop
    pop_exec.24 2

skip_vec_loop:
    pop_exec.24 1
    iadd r8, raw=03 20 18 28 13 04                    ; tail_k = (K4 << 2) + lane
    icmp r8, 0x19, 0x0502                             ; tail_k < K
    if_exec 1
    jmp_exec_none skip_tail_loop

    loop_begin 0x1a

tail_loop:
    device_load.f16 r4, [buf0 + idx], b2=0x24, addr=082000
    wait 0x64
    device_load.f16 r6, [buf1 + idx], b2=0x44, addr=082000
    wait 0x44
    iadd r8, raw=03 40 40 88 15 04                    ; tail_k += 32
    icmp r8, 0x19, 0x0502                             ; tail_k < K
    ffma.f16 r5, r4l.f16, r6l.f16, r5
    while_exec 2
    jmp_exec_any tail_loop
    pop_exec 2

skip_tail_loop:
    pop_exec 1
    simd_sum r0, r5                                   ; 32-lane hardware FP32 sum
    icmp.eq r3, 0                                     ; lane == 0u
    if_exec 1
    f2f16 r0l.f16, r0
    device_store.f16 [buf2 + idx], r0l, addr=022100, cache=0010
    wait 0x11

exit:
    pop_exec 2
    stop
