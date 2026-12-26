/* stub.S - 每一段 (slice) 的啟動與結束處理。位置無關，由 ckpt 放在程式後面的空記憶體。
 *   entry  : 還原 x1-x31、設 minstret、mcycle 歸零，用 mret 跳到這一段的起點
 *   handler: 執行到終點 (該處被換成 c.ebreak) 時進來，先讀 mcycle / minstret，再檢查狀態
 * 編譯: riscv64-unknown-elf-gcc -march=rv64im_zicsr -mabi=lp64 -mcmodel=medany -Os -fpic -ffreestanding
 *       -fno-builtin -nostdlib -nostartfiles -Wl,-Ttext=0 -Wl,-e,entry -o stub.elf stub.S stub.c
 *       再 objcopy -O binary，內容放進 ckpt.c 的 stub_bin
 * 參數區在 entry + 0x1000，配置見 ckpt.c 的 struct param。 */
    .section .text.entry
    .globl entry
entry:
    auipc t6, 1                  /* t6 = entry + 0x1000 = 參數區 */
    csrw  mscratch, t6
    lla   t0, handler
    csrw  mtvec, t0
    li    t0, 0x1800             /* mstatus.MPP = M */
    csrs  mstatus, t0
    ld    t0, 0(t6)              /* 起點 pc */
    csrw  mepc, t0
    ld    t0, 8(t6)              /* 起點的 minstret */
    csrw  minstret, t0
    .irp  r,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    ld    x\r, 64+8*\r(t6)
    .endr
    csrw  mcycle, x0
    mret

    .balign 4
handler:
    csrrw t6, mscratch, t6
    sd    t5, 320+8*30(t6)
    csrr  t5, mcycle
    sd    t5, 576(t6)
    csrr  t5, minstret
    sd    t5, 584(t6)
    .irp  r,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29
    sd    x\r, 320+8*\r(t6)
    .endr
    csrr  t5, mscratch
    sd    t5, 320+8*31(t6)
    csrr  a1, mcause
    csrr  a2, mepc
    mv    a0, t6
    li    t0, 0x3000
    add   sp, t6, t0             /* 參數區之後的 8 KB 當 stack */
    j     check
