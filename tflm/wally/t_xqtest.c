/*
 * t_xqtest.c -- CV-Wally RTL smoke test for the custom-0 decode path.
 *
 *   xqtest rd, rs1, rs2      rd = rs1 + rs2      (.insn r 0x0b, 0, 0)
 *
 * Checks that the decoder accepts custom-0, that the result comes back
 * through the MDU, and that the MDU hazard logic (1-cycle stall, then
 * forwarding from Writeback) works when the result is used immediately.
 *
 * Exit via HTIF tohost: 1 = pass, (n << 1) | 1 = first failing check n.
 * Same convention as Spike and the Wally testbench.
 *
 * Build and run (bash, after `source ~/ca-project/wally-env.sh`):
 *   riscv64-unknown-elf-gcc -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany \
 *     -O2 -nostdlib -nostartfiles -ffreestanding \
 *     -T ~/ca-project/repo/tests/env/link.ld t_xqtest.c -o t_xqtest.elf
 *   spike --isa=rv64imc_zicsr t_xqtest.elf ; echo $?      # reference: 0
 *   wsim rv64gc $PWD/t_xqtest.elf --sim vcs
 */
#include <stdint.h>

volatile uint64_t tohost __attribute__((section(".tohost"))) = 0;
volatile uint64_t fromhost __attribute__((section(".tohost"))) = 0;

static void finish(uint64_t code) {
  tohost = (code << 1) | 1;
  for (;;) {
  }
}

static inline int64_t xqtest(int64_t a, int64_t b) {
  int64_t r;
  __asm__ volatile(".insn r 0x0b, 0, 0, %0, %1, %2" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

static int n_check;
static void check(int64_t got, int64_t want) {
  ++n_check;
  if (got != want) finish((uint64_t)n_check);
}

/* volatile so the compiler cannot fold the operands into constants */
static volatile int64_t va = 3, vb = 4, vneg = -10, vbig = 0x7fffffffffffffffLL, vone = 1;

int main(void) {
  n_check = 0;  /* .bss is not cleared (no crt0) */

  /* 1-4: plain results */
  check(xqtest(va, vb), 7);
  check(xqtest(vneg, vb), -6);
  check(xqtest(vbig, vone), (int64_t)0x8000000000000000ULL);  /* 64-bit wrap */
  check(xqtest(0, 0), 0);

  /* 5: back-to-back dependency, rs1 of the second xqtest is rd of the first.
        Forces MDUStallD, then forwarding from Writeback. */
  {
    int64_t a = va, b = vb, r;
    __asm__ volatile(
        ".insn r 0x0b, 0, 0, %0, %1, %2\n\t"
        ".insn r 0x0b, 0, 0, %0, %0, %2\n\t"
        : "=&r"(r) : "r"(a), "r"(b));
    check(r, 11);
  }

  /* 6: result consumed immediately by an ordinary ALU instruction (rs2 side) */
  {
    int64_t a = va, b = vb, r;
    __asm__ volatile(
        ".insn r 0x0b, 0, 0, %0, %1, %2\n\t"
        "sub %0, %1, %0\n\t"
        : "=&r"(r) : "r"(a), "r"(b));
    check(r, 3 - 7);
  }

  /* 7: mul and xqtest back to back; the MDU result mux must pick the right one */
  {
    int64_t a = va, b = vb, m, x;
    __asm__ volatile(
        "mul %0, %2, %3\n\t"
        ".insn r 0x0b, 0, 0, %1, %2, %3\n\t"
        : "=&r"(m), "=&r"(x) : "r"(a), "r"(b));
    check(m, 12);
    check(x, 7);
  }

  /* 9: xqtest followed by mul that uses its result */
  {
    int64_t a = va, b = vb, r;
    __asm__ volatile(
        ".insn r 0x0b, 0, 0, %0, %1, %2\n\t"
        "mul %0, %0, %2\n\t"
        : "=&r"(r) : "r"(a), "r"(b));
    check(r, 7 * 4);
  }

  /* 10: result stored immediately */
  {
    static volatile int64_t mem = 0;
    int64_t a = vneg, b = vneg;
    __asm__ volatile(
        ".insn r 0x0b, 0, 0, t0, %1, %2\n\t"
        "sd t0, 0(%0)\n\t"
        :
        : "r"(&mem), "r"(a), "r"(b)
        : "t0", "memory");
    check(mem, -20);
  }

  /* 11: loop accumulation, like the kernels do */
  {
    int64_t acc = 0;
    for (int i = 1; i <= 100; ++i) acc = xqtest(acc, i);
    check(acc, 5050);
  }

  finish(0);
  return 0;
}

void _start(void) __attribute__((naked, section(".text.init")));
void _start(void) {
  __asm__ volatile(
      "la sp, _stack_top\n\t"
      "call main\n\t"
      "1: j 1b\n\t");
}
