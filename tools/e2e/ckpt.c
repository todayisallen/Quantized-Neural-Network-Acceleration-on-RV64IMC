/* ckpt.c - 把一次完整的推論切成許多段，讓每一段可以各自在 RTL 上跑。
 *
 *   gcc -std=gnu99 -O2 -o ckpt ckpt.c
 *   ./ckpt split nn_bare OUTDIR [TMAX]   跑一次完整程式並切段 (TMAX = 每段目標指令數，預設 3000 萬)
 *   ./ckpt elf OUTDIR 編號 out.elf       產生某一段的 ELF
 *
 * 內含一個 RV64IMC + Zicsr + xqmac8/xqrq 的指令模擬器，只用來產生各段的起始狀態與預期的
 * 結束狀態；cycle 數完全來自 RTL。模擬器本身由兩件事驗證：程式自己的 BITEXACT 比對，
 * 以及每一段在 RTL 上結束時與它的狀態比對。
 *
 * 切點：(1) 每個 operator 開始的地方 (CountProfiler::BeginEvent)；(2) 太長的 operator 再切在
 * 某個迴圈的開頭 (自動挑選：每段不超過 TMAX 的前提下，次數最少的迴圈，例如每列一次)。一段從切點那條指令之後開始，跑到下一個切點之前，
 * 所以每段比原程式少算切點那 1 條指令。
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <elf.h>
#include <sys/stat.h>
#ifndef EM_RISCV
#define EM_RISCV 243            /* CentOS 7 的 elf.h 沒有 */
#endif
typedef uint64_t u64; typedef int64_t i64; typedef uint32_t u32; typedef int32_t i32;
typedef unsigned __int128 u128; typedef __int128 i128;
/* 每段的啟動與檢查程式：由 stub.S + stub.c 編出來的機器碼 (原始碼附在旁邊，執行時不需要) */
#define STUB_INSTRET 33
static const unsigned char stub_bin[1168] = {
0x97,0x1f,0x00,0x00,0x73,0x90,0x0f,0x34,0x97,0x02,0x00,0x00,0x93,0x82,0xc2,0x0a,0x73,0x90,0x52,0x30,
0xb7,0x22,0x00,0x00,0x9b,0x82,0x02,0x80,0x73,0xa0,0x02,0x30,0x83,0xb2,0x0f,0x00,0x73,0x90,0x12,0x34,
0x83,0xb2,0x8f,0x00,0x73,0x90,0x22,0xb0,0x83,0xb0,0x8f,0x04,0x03,0xb1,0x0f,0x05,0x83,0xb1,0x8f,0x05,
0x03,0xb2,0x0f,0x06,0x83,0xb2,0x8f,0x06,0x03,0xb3,0x0f,0x07,0x83,0xb3,0x8f,0x07,0x03,0xb4,0x0f,0x08,
0x83,0xb4,0x8f,0x08,0x03,0xb5,0x0f,0x09,0x83,0xb5,0x8f,0x09,0x03,0xb6,0x0f,0x0a,0x83,0xb6,0x8f,0x0a,
0x03,0xb7,0x0f,0x0b,0x83,0xb7,0x8f,0x0b,0x03,0xb8,0x0f,0x0c,0x83,0xb8,0x8f,0x0c,0x03,0xb9,0x0f,0x0d,
0x83,0xb9,0x8f,0x0d,0x03,0xba,0x0f,0x0e,0x83,0xba,0x8f,0x0e,0x03,0xbb,0x0f,0x0f,0x83,0xbb,0x8f,0x0f,
0x03,0xbc,0x0f,0x10,0x83,0xbc,0x8f,0x10,0x03,0xbd,0x0f,0x11,0x83,0xbd,0x8f,0x11,0x03,0xbe,0x0f,0x12,
0x83,0xbe,0x8f,0x12,0x03,0xbf,0x0f,0x13,0x83,0xbf,0x8f,0x13,0x73,0x10,0x00,0xb0,0x73,0x00,0x20,0x30,
0xf3,0x9f,0x0f,0x34,0x23,0xb8,0xef,0x23,0x73,0x2f,0x00,0xb0,0x23,0xb0,0xef,0x25,0x73,0x2f,0x20,0xb0,
0x23,0xb4,0xef,0x25,0x23,0xb4,0x1f,0x14,0x23,0xb8,0x2f,0x14,0x23,0xbc,0x3f,0x14,0x23,0xb0,0x4f,0x16,
0x23,0xb4,0x5f,0x16,0x23,0xb8,0x6f,0x16,0x23,0xbc,0x7f,0x16,0x23,0xb0,0x8f,0x18,0x23,0xb4,0x9f,0x18,
0x23,0xb8,0xaf,0x18,0x23,0xbc,0xbf,0x18,0x23,0xb0,0xcf,0x1a,0x23,0xb4,0xdf,0x1a,0x23,0xb8,0xef,0x1a,
0x23,0xbc,0xff,0x1a,0x23,0xb0,0x0f,0x1d,0x23,0xb4,0x1f,0x1d,0x23,0xb8,0x2f,0x1d,0x23,0xbc,0x3f,0x1d,
0x23,0xb0,0x4f,0x1f,0x23,0xb4,0x5f,0x1f,0x23,0xb8,0x6f,0x1f,0x23,0xbc,0x7f,0x1f,0x23,0xb0,0x8f,0x21,
0x23,0xb4,0x9f,0x21,0x23,0xb8,0xaf,0x21,0x23,0xbc,0xbf,0x21,0x23,0xb0,0xcf,0x23,0x23,0xb4,0xdf,0x23,
0x73,0x2f,0x00,0x34,0x23,0xbc,0xef,0x23,0xf3,0x25,0x20,0x34,0x73,0x26,0x10,0x34,0x13,0x85,0x0f,0x00,
0xb7,0x32,0x00,0x00,0x33,0x81,0x5f,0x00,0x6f,0x00,0x00,0x0a,0x83,0x36,0x85,0x03,0x13,0x07,0x10,0x10,
0x13,0x17,0x07,0x03,0x93,0x07,0x07,0x02,0x23,0xb0,0xf6,0x00,0x83,0x37,0x85,0x03,0xb3,0xe5,0xe5,0x00,
0x13,0x01,0x01,0xfe,0x23,0xb0,0xb7,0x00,0x03,0x37,0x85,0x03,0x93,0x07,0x10,0x10,0x93,0x97,0x07,0x03,
0x93,0x87,0xd7,0x03,0x23,0x30,0xf7,0x00,0x13,0x07,0x81,0x00,0x93,0x07,0x00,0x00,0x13,0x08,0x07,0x00,
0x93,0x05,0xa0,0x00,0x93,0x08,0x90,0x00,0xb3,0x76,0xb6,0x02,0x9b,0x87,0x17,0x00,0x13,0x07,0x17,0x00,
0x9b,0x86,0x06,0x03,0xa3,0x0f,0xd7,0xfe,0x93,0x06,0x06,0x00,0x33,0x56,0xb6,0x02,0xe3,0xe2,0xd8,0xfe,
0x93,0x06,0x10,0x10,0x93,0x96,0x06,0x03,0x33,0x07,0xf8,0x00,0x03,0x47,0xf7,0xff,0x03,0x36,0x85,0x03,
0x93,0x87,0xf7,0xff,0x33,0x67,0xd7,0x00,0x23,0x30,0xe6,0x00,0x1b,0x87,0x07,0x00,0xe3,0x12,0x07,0xfe,
0x13,0x01,0x01,0x02,0x67,0x80,0x00,0x00,0x13,0x01,0x01,0xfd,0x23,0x38,0x21,0x01,0x13,0x09,0x06,0x00,
0x03,0x36,0x85,0x24,0x23,0x30,0x81,0x02,0x23,0x3c,0x91,0x00,0x23,0x30,0x41,0x01,0x23,0x34,0x11,0x02,
0x23,0x34,0x31,0x01,0x13,0x06,0xc6,0xff,0x23,0x34,0xc5,0x24,0x93,0x07,0x30,0x00,0x13,0x04,0x05,0x00,
0x13,0x8a,0x05,0x00,0x93,0x04,0x10,0x00,0x63,0x98,0xf5,0x00,0x83,0x34,0x05,0x01,0xb3,0x84,0x24,0x41,
0xb3,0x34,0x90,0x00,0x93,0x09,0x84,0x14,0x13,0x07,0x04,0x24,0x93,0x87,0x09,0x00,0x83,0xb5,0x07,0x00,
0x83,0xb6,0x87,0x11,0x63,0x84,0xd5,0x00,0x93,0xe4,0x24,0x00,0x93,0x87,0x87,0x00,0xe3,0x96,0xe7,0xfe,
0x83,0x38,0x04,0x02,0x37,0x38,0x00,0x00,0x33,0x08,0x04,0x01,0x93,0x05,0x00,0x00,0x13,0x07,0x00,0x00,
0x93,0x07,0x00,0x00,0x37,0x13,0x00,0x00,0x63,0x92,0xb8,0x1a,0x83,0x36,0x84,0x02,0x63,0x96,0xf6,0x00,
0x83,0x37,0x04,0x03,0x63,0x84,0xe7,0x00,0x93,0xe4,0x44,0x00,0x83,0x37,0x84,0x01,0x63,0x04,0xf6,0x00,
0x93,0xe4,0x84,0x00,0x03,0x37,0x84,0x03,0x93,0x07,0x10,0x10,0x93,0x97,0x07,0x03,0x93,0x87,0xa7,0x00,
0x23,0x30,0xf7,0x00,0x03,0x37,0x84,0x03,0x93,0x07,0x10,0x10,0x93,0x97,0x07,0x03,0x93,0x87,0x37,0x05,
0x23,0x30,0xf7,0x00,0x03,0x37,0x84,0x03,0x93,0x07,0x10,0x10,0x93,0x97,0x07,0x03,0x93,0x87,0xc7,0x04,
0x23,0x30,0xf7,0x00,0x03,0x37,0x84,0x03,0x93,0x07,0x10,0x10,0x93,0x97,0x07,0x03,0x93,0x87,0x97,0x04,
0x23,0x30,0xf7,0x00,0x03,0x37,0x84,0x03,0x93,0x07,0x10,0x10,0x93,0x97,0x07,0x03,0x93,0x87,0x37,0x04,
0x23,0x30,0xf7,0x00,0x03,0x37,0x84,0x03,0x93,0x07,0x10,0x10,0x93,0x97,0x07,0x03,0x93,0x87,0x57,0x04,
0x23,0x30,0xf7,0x00,0x03,0x36,0x04,0x25,0x93,0x05,0x90,0x06,0x13,0x05,0x04,0x00,0xef,0xf0,0x1f,0xe3,
0x03,0x36,0x04,0x24,0x93,0x05,0x30,0x06,0x13,0x05,0x04,0x00,0xef,0xf0,0x1f,0xe2,0x83,0x37,0x84,0x24,
0x03,0x36,0x84,0x00,0x93,0x05,0xe0,0x06,0x93,0x87,0xf7,0xfd,0x33,0x86,0xc7,0x40,0x13,0x05,0x04,0x00,
0xef,0xf0,0x5f,0xe0,0x83,0x37,0x84,0x24,0x03,0x36,0x84,0x01,0x93,0x05,0x40,0x06,0x93,0x87,0x87,0x3e,
0x33,0x86,0xc7,0x40,0x13,0x05,0x04,0x00,0xef,0xf0,0x9f,0xde,0x13,0x86,0x04,0x00,0x93,0x05,0x50,0x06,
0x13,0x05,0x04,0x00,0xef,0xf0,0x9f,0xdd,0x93,0xf7,0x14,0x00,0x63,0x8a,0x07,0x02,0x13,0x06,0x0a,0x00,
0x93,0x05,0xd0,0x06,0x13,0x05,0x04,0x00,0xef,0xf0,0x1f,0xdc,0x13,0x06,0x09,0x00,0x93,0x05,0x00,0x07,
0x13,0x05,0x04,0x00,0xef,0xf0,0x1f,0xdb,0x03,0x36,0x04,0x01,0x93,0x05,0x00,0x05,0x13,0x05,0x04,0x00,
0xef,0xf0,0x1f,0xda,0x93,0xf7,0x24,0x00,0x63,0x8a,0x07,0x02,0x13,0x09,0x10,0x00,0x13,0x0a,0x00,0x02,
0x03,0xb7,0x09,0x00,0x83,0xb7,0x89,0x11,0x63,0x0a,0xf7,0x00,0x13,0x06,0x09,0x00,0x93,0x05,0x80,0x07,
0x13,0x05,0x04,0x00,0xef,0xf0,0x5f,0xd7,0x13,0x09,0x19,0x00,0x93,0x89,0x89,0x00,0xe3,0x1e,0x49,0xfd,
0x03,0x37,0x84,0x03,0x93,0x07,0x10,0x10,0x93,0x97,0x07,0x03,0x93,0x87,0xa7,0x00,0x23,0x30,0xf7,0x00,
0x93,0x07,0x10,0x00,0x63,0x86,0x04,0x00,0x93,0x94,0x14,0x00,0x93,0xe7,0x14,0x00,0x03,0x37,0x84,0x03,
0x23,0x30,0xf7,0x00,0x6f,0x00,0x00,0x00,0x83,0x36,0x08,0x00,0x13,0x05,0x10,0x08,0x33,0x8e,0x66,0x00,
0x63,0x74,0xde,0x00,0x13,0x05,0x10,0x00,0x13,0x05,0xf5,0xff,0x63,0x18,0x05,0x00,0x93,0x85,0x15,0x00,
0x13,0x08,0x88,0x00,0x6f,0xf0,0x9f,0xe3,0x03,0xbe,0x06,0x00,0x93,0x86,0x06,0x02,0xb3,0x87,0xc7,0x01,
0x03,0xbe,0x86,0xfe,0x33,0x07,0xf7,0x00,0xb3,0x87,0xc7,0x01,0x03,0xbe,0x06,0xff,0x33,0x07,0xf7,0x00,
0xb3,0x87,0xc7,0x01,0x03,0xbe,0x86,0xff,0x33,0x07,0xf7,0x00,0xb3,0x87,0xc7,0x01,0x33,0x07,0xf7,0x00,
0x6f,0xf0,0x9f,0xfb,0x00,0x00,0x00,0x00,
};

#define BASE 0x80000000ULL
#define RAMSZ (128u << 20)
#define PG 4096
#define NPG (RAMSZ / PG)
#define MAXSL 20000
#define MAXHEAD 4096          /* 候選切點 (迴圈開頭) 最多出現幾次 */
static uint8_t *ram;
static u64 tohost, sym_begin, sym_end, stack_top, rw_lo;
static void die(const char *m) { fprintf(stderr, "錯誤: %s\n", m); exit(1); }

/* ------------------------------------------------------------------ ELF */
static u64 text_lo = ~0ULL, text_hi;
static void load_elf(const char *fn) {
  FILE *f = fopen(fn, "rb"); if (!f) die("打不開 ELF");
  fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
  uint8_t *b = malloc(n); if (fread(b, 1, n, f) != (size_t)n) die("讀 ELF 失敗"); fclose(f);
  Elf64_Ehdr *e = (void *)b;
  if (memcmp(b, ELFMAG, 4) || e->e_machine != EM_RISCV) die("不是 RISC-V ELF");
  Elf64_Phdr *p = (void *)(b + e->e_phoff);
  for (int i = 0; i < e->e_phnum; i++)
    if (p[i].p_type == PT_LOAD && p[i].p_filesz) {
      if (p[i].p_paddr < BASE || p[i].p_paddr + p[i].p_memsz > BASE + RAMSZ) die("段落在 RAM 之外");
      memcpy(ram + p[i].p_paddr - BASE, b + p[i].p_offset, p[i].p_filesz);
    }
  Elf64_Shdr *s = (void *)(b + e->e_shoff);
  const char *sn = (char *)b + s[e->e_shstrndx].sh_offset;
  for (int i = 0; i < e->e_shnum; i++) {
    if (!strcmp(sn + s[i].sh_name, ".text")) { text_lo = s[i].sh_addr; text_hi = s[i].sh_addr + s[i].sh_size; }
    if (s[i].sh_type != SHT_SYMTAB) continue;
    Elf64_Sym *y = (void *)(b + s[i].sh_offset); const char *st = (char *)b + s[s[i].sh_link].sh_offset;
    for (u64 k = 0; k < s[i].sh_size / sizeof *y; k++) {
      const char *m = st + y[k].st_name;
      if (!strcmp(m, "tohost")) tohost = y[k].st_value;
      else if (!strcmp(m, "_stack_top")) stack_top = y[k].st_value;
      else if (!strcmp(m, "_bss_start")) rw_lo = y[k].st_value;
      else if (strstr(m, "CountProfiler10BeginEvent")) sym_begin = y[k].st_value;
      else if (strstr(m, "CountProfiler8EndEvent")) sym_end = y[k].st_value;
    }
  }
  free(b);
  if (!tohost || !stack_top || !sym_begin || !sym_end || !text_hi) die("ELF 缺少需要的符號");
  stack_top = (stack_top + PG - 1) & ~(u64)(PG - 1);
}

/* ------------------------------------------------------------- 指令模擬器 */
enum { ILL, LUI, AUIPC, JAL, JALR, BEQ, BNE, BLT, BGE, BLTU, BGEU, LB, LH, LW, LD, LBU, LHU, LWU, SB, SH, SW, SD,
  ADDI, SLTI, SLTIU, XORI, ORI, ANDI, SLLI, SRLI, SRAI, ADDIW, SLLIW, SRLIW, SRAIW,
  ADD, SUB, SLL, SLT, SLTU, XOR, SRL, SRA, OR, AND, ADDW, SUBW, SLLW, SRLW, SRAW,
  MUL, MULH, MULHSU, MULHU, DIV, DIVU, REM, REMU, MULW, DIVW, DIVUW, REMW, REMUW, FENCE, CSR, XQT, XQM, XQR };
typedef struct { uint8_t op, rd, rs1, rs2, len, f3; i32 imm; } Insn;
static Insn *dec; static uint8_t *decd;
static u64 x[32], pc, icount; static int halted, exitcode, quiet;
static uint8_t *dirty; static u32 *dlist; static u32 nd;

static i32 sx(u32 v, int b) { return (i32)(v << (32 - b)) >> (32 - b); }
static Insn mk(int op, int rd, int r1, int r2, i32 imm) { Insn i = {op, rd, r1, r2, 2, 0, imm}; return i; }
#define B(v, h, l) (((v) >> (l)) & ((1u << ((h) - (l) + 1)) - 1))
static Insn decc(u32 c) {
  int f = B(c, 15, 13), rd = B(c, 11, 7), r2 = B(c, 6, 2), p1 = B(c, 9, 7) + 8, p2 = B(c, 4, 2) + 8;
  i32 im6 = sx(B(c, 12, 12) << 5 | r2, 6), sh = B(c, 12, 12) << 5 | r2;
  switch ((c & 3) << 3 | f) {
    case 0: { i32 u = B(c,10,7) << 6 | B(c,12,11) << 4 | B(c,5,5) << 3 | B(c,6,6) << 2; if (!u) break; return mk(ADDI, p2, 2, 0, u); }
    case 2: return mk(LW, p2, p1, 0, B(c,5,5) << 6 | B(c,12,10) << 3 | B(c,6,6) << 2);
    case 3: return mk(LD, p2, p1, 0, B(c,6,5) << 6 | B(c,12,10) << 3);
    case 6: return mk(SW, 0, p1, p2, B(c,5,5) << 6 | B(c,12,10) << 3 | B(c,6,6) << 2);
    case 7: return mk(SD, 0, p1, p2, B(c,6,5) << 6 | B(c,12,10) << 3);
    case 8: return mk(ADDI, rd, rd, 0, im6);
    case 9: return mk(ADDIW, rd, rd, 0, im6);
    case 10: return mk(ADDI, rd, 0, 0, im6);
    case 11: if (rd == 2) return mk(ADDI, 2, 2, 0, sx(B(c,12,12) << 9 | B(c,4,3) << 7 | B(c,5,5) << 6 | B(c,2,2) << 5 | B(c,6,6) << 4, 10));
             return mk(LUI, rd, 0, 0, im6 << 12);
    case 12: switch (B(c, 11, 10)) {
        case 0: return mk(SRLI, p1, p1, 0, sh);
        case 1: return mk(SRAI, p1, p1, 0, sh);
        case 2: return mk(ANDI, p1, p1, 0, im6);
        default: { static const uint8_t t[8] = {SUB, XOR, OR, AND, SUBW, ADDW, ILL, ILL};
                   return mk(t[B(c,12,12) << 2 | B(c,6,5)], p1, p1, p2, 0); } }
    case 13: return mk(JAL, 0, 0, 0, sx(B(c,12,12) << 11 | B(c,8,8) << 10 | B(c,10,9) << 8 | B(c,6,6) << 7 | B(c,7,7) << 6 | B(c,2,2) << 5 | B(c,11,11) << 4 | B(c,5,3) << 1, 12));
    case 14: case 15: return mk(f == 6 ? BEQ : BNE, 0, p1, 0, sx(B(c,12,12) << 8 | B(c,6,5) << 6 | B(c,2,2) << 5 | B(c,11,10) << 3 | B(c,4,3) << 1, 9));
    case 16: return mk(SLLI, rd, rd, 0, sh);
    case 18: return mk(LW, rd, 2, 0, B(c,3,2) << 6 | B(c,12,12) << 5 | B(c,6,4) << 2);
    case 19: return mk(LD, rd, 2, 0, B(c,4,2) << 6 | B(c,12,12) << 5 | B(c,6,5) << 3);
    case 20: if (!B(c,12,12)) return r2 ? mk(ADD, rd, 0, r2, 0) : mk(JALR, 0, rd, 0, 0);
             if (r2) return mk(ADD, rd, rd, r2, 0);
             if (rd) return mk(JALR, 1, rd, 0, 0);
             break;
    case 22: return mk(SW, 0, 2, r2, B(c,8,7) << 6 | B(c,12,9) << 2);
    case 23: return mk(SD, 0, 2, r2, B(c,9,7) << 6 | B(c,12,10) << 3);
  }
  return mk(ILL, 0, 0, 0, 0);
}
static Insn decode(u64 a) {
  u32 w; memcpy(&w, ram + a - BASE, 4);
  if ((w & 3) != 3) return decc(w & 0xffff);
  int rd = B(w,11,7), f3 = B(w,14,12), r1 = B(w,19,15), r2 = B(w,24,20), f7 = w >> 25, op = ILL;
  i32 im = (i32)w >> 20;
  switch (w & 0x7f) {
    case 0x37: op = LUI; im = w & 0xfffff000; break;
    case 0x17: op = AUIPC; im = w & 0xfffff000; break;
    case 0x6f: op = JAL; im = sx(B(w,31,31) << 20 | B(w,19,12) << 12 | B(w,20,20) << 11 | B(w,30,21) << 1, 21); break;
    case 0x67: op = JALR; break;
    case 0x63: { static const uint8_t t[8] = {BEQ, BNE, ILL, ILL, BLT, BGE, BLTU, BGEU}; op = t[f3];
      im = sx(B(w,31,31) << 12 | B(w,7,7) << 11 | B(w,30,25) << 5 | B(w,11,8) << 1, 13); break; }
    case 0x03: { static const uint8_t t[8] = {LB, LH, LW, LD, LBU, LHU, LWU, ILL}; op = t[f3]; break; }
    case 0x23: { static const uint8_t t[8] = {SB, SH, SW, SD}; op = t[f3]; im = sx(f7 << 5 | rd, 12); break; }
    case 0x13: { static const uint8_t t[8] = {ADDI, SLLI, SLTI, SLTIU, XORI, SRLI, ORI, ANDI}; op = t[f3];
      if (f3 == 1) im &= 63; if (f3 == 5) { if (im & 0x400) op = SRAI; im &= 63; } break; }
    case 0x1b: op = f3 == 0 ? ADDIW : f3 == 1 ? SLLIW : f3 == 5 ? ((im & 0x400) ? SRAIW : SRLIW) : ILL; if (f3) im &= 31; break;
    case 0x33: { static const uint8_t t[8] = {ADD, SLL, SLT, SLTU, XOR, SRL, OR, AND};
      if (f7 == 0) op = t[f3]; else if (f7 == 32) op = f3 == 0 ? SUB : f3 == 5 ? SRA : ILL; else if (f7 == 1) op = MUL + f3; break; }
    case 0x3b: { if (f7 == 0) op = f3 == 0 ? ADDW : f3 == 1 ? SLLW : f3 == 5 ? SRLW : ILL;
      else if (f7 == 32) op = f3 == 0 ? SUBW : f3 == 5 ? SRAW : ILL;
      else if (f7 == 1) { static const uint8_t t[8] = {MULW, ILL, ILL, ILL, DIVW, DIVUW, REMW, REMUW}; op = t[f3]; } break; }
    case 0x0f: op = FENCE; break;
    case 0x73: if (f3) op = CSR; break;
    case 0x0b: if (f7 == 0 && f3 < 3) op = XQT + f3; break;
  }
  Insn i = {op, rd, r1, r2, 4, f3, im}; return i;
}
static inline uint8_t *M(u64 a, int n) {
  if (a < BASE || a + n > BASE + RAMSZ) { fprintf(stderr, "pc=%lx 存取 %lx\n", (long)pc, (long)a); die("記憶體位址超出 RAM"); }
  return ram + (a - BASE);
}
static inline void st(u64 a, u64 v, int n) {
  uint8_t *p = M(a, n); memcpy(p, &v, n);
  for (u32 g = (a - BASE) / PG; g <= (a + n - 1 - BASE) / PG; g++) if (!dirty[g]) { dirty[g] = 1; dlist[nd++] = g; }
  if (a == tohost && n == 8 && v) {
    if ((v >> 48) == 0x0101) { if (!quiet) putchar((int)(v & 0xff)); memset(p, 0, 8); }   /* 與 Spike 相同：取走後歸零 */
    else { halted = 1; exitcode = (int)(v >> 1); }
  }
}
static u64 xqrq(u64 r1, u64 r2) {            /* 與 Spike 的 insns/xqrq.h 相同 */
  i32 acc = (i32)r1, mult = (i32)(r2 >> 32), sh = (int8_t)(r2 >> 24), off = (int8_t)(r2 >> 16), lo = (int8_t)(r2 >> 8), hi = (int8_t)r2;
  int left = sh > 0 ? sh : 0, right = sh > 0 ? 0 : -sh;
  i32 xx = (i32)((u32)acc << left); i64 ab = (i64)xx * mult; i32 nd_ = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
  i32 v = (i32)((ab + nd_) / (1LL << 31));
  if (xx == INT32_MIN && mult == INT32_MIN) v = INT32_MAX;
  if (right > 0) { i32 m = (i32)((1LL << right) - 1), rem = v & m, th = (m >> 1) + (v < 0); v = (v >> right) + (rem > th); }
  v = (i32)((u32)v + (u32)off); if (v < lo) v = lo; if (v > hi) v = hi; return (u64)(i64)v;
}
static inline void step(void) {
  u64 a = pc, h = (a - BASE) >> 1; 
  if (a < text_lo || a >= text_hi) { fprintf(stderr, "pc=%lx\n", (long)a); die("執行到 .text 之外"); }
  if (!decd[h]) { dec[h] = decode(a); decd[h] = 1; }
  Insn *i = &dec[h]; u64 r1 = x[i->rs1], r2 = x[i->rs2], im = (u64)(i64)i->imm, r = 0, npc = a + i->len; int w = 1;
#define LDR(t) { t v_; memcpy(&v_, M(r1 + im, sizeof v_), sizeof v_); r = (u64)(i64)v_; } break
#define LDU(t) { t v_; memcpy(&v_, M(r1 + im, sizeof v_), sizeof v_); r = v_; } break
#define BR(c) if (c) npc = a + im; w = 0; break
#define W32(e) r = (u64)(i64)(i32)(e); break
  switch (i->op) {
    case LUI: r = im; break;           case AUIPC: r = a + im; break;
    case JAL: r = npc; npc = a + im; break;
    case JALR: r = npc; npc = (r1 + im) & ~1ULL; break;
    case BEQ: BR(r1 == r2);            case BNE: BR(r1 != r2);
    case BLT: BR((i64)r1 < (i64)r2);   case BGE: BR((i64)r1 >= (i64)r2);
    case BLTU: BR(r1 < r2);            case BGEU: BR(r1 >= r2);
    case LB: LDR(int8_t); case LH: LDR(int16_t); case LW: LDR(int32_t); case LD: LDU(uint64_t);
    case LBU: LDU(uint8_t); case LHU: LDU(uint16_t); case LWU: LDU(uint32_t);
    case SB: st(r1 + im, r2, 1); w = 0; break; case SH: st(r1 + im, r2, 2); w = 0; break;
    case SW: st(r1 + im, r2, 4); w = 0; break; case SD: st(r1 + im, r2, 8); w = 0; break;
    case ADDI: r = r1 + im; break;     case SLTI: r = (i64)r1 < (i64)im; break; case SLTIU: r = r1 < im; break;
    case XORI: r = r1 ^ im; break;     case ORI: r = r1 | im; break;            case ANDI: r = r1 & im; break;
    case SLLI: r = r1 << im; break;    case SRLI: r = r1 >> im; break;          case SRAI: r = (u64)((i64)r1 >> im); break;
    case ADDIW: W32(r1 + im);          case SLLIW: W32((u32)r1 << im);
    case SRLIW: W32((u32)r1 >> im);    case SRAIW: W32((i32)r1 >> im);
    case ADD: r = r1 + r2; break;      case SUB: r = r1 - r2; break;            case SLL: r = r1 << (r2 & 63); break;
    case SLT: r = (i64)r1 < (i64)r2; break; case SLTU: r = r1 < r2; break;      case XOR: r = r1 ^ r2; break;
    case SRL: r = r1 >> (r2 & 63); break; case SRA: r = (u64)((i64)r1 >> (r2 & 63)); break;
    case OR: r = r1 | r2; break;       case AND: r = r1 & r2; break;
    case ADDW: W32(r1 + r2);           case SUBW: W32(r1 - r2);                 case SLLW: W32((u32)r1 << (r2 & 31));
    case SRLW: W32((u32)r1 >> (r2 & 31)); case SRAW: W32((i32)r1 >> (r2 & 31));
    case MUL: r = r1 * r2; break;      case MULH: r = (u64)(((i128)(i64)r1 * (i64)r2) >> 64); break;
    case MULHSU: r = (u64)(((i128)(i64)r1 * (i128)(u128)r2) >> 64); break;
    case MULHU: r = (u64)(((u128)r1 * r2) >> 64); break;
    case DIV: r = !r2 ? ~0ULL : (r1 == 1ULL << 63 && r2 == ~0ULL) ? r1 : (u64)((i64)r1 / (i64)r2); break;
    case DIVU: r = r2 ? r1 / r2 : ~0ULL; break;
    case REM: r = !r2 ? r1 : (r2 == ~0ULL) ? 0 : (u64)((i64)r1 % (i64)r2); break;
    case REMU: r = r2 ? r1 % r2 : r1; break;
    case MULW: W32(r1 * r2);
    case DIVW: W32(!(i32)r2 ? -1 : (i32)r2 == -1 ? (i32)(0u - (u32)r1) : (i32)r1 / (i32)r2);
    case DIVUW: W32((u32)r2 ? (u32)r1 / (u32)r2 : ~0u);
    case REMW: W32(!(i32)r2 ? (i32)r1 : (i32)r2 == -1 ? 0 : (i32)r1 % (i32)r2);
    case REMUW: W32((u32)r2 ? (u32)r1 % (u32)r2 : (u32)r1);
    case FENCE: w = 0; break;
    case CSR: { u32 c = i->imm & 0xfff; if ((c != 0xc02 && c != 0xc00 && c != 0xb02 && c != 0xb00) || i->rs1) die("用到沒支援的 CSR");
                r = icount; break; }
    case XQT: r = r1 + r2; break;
    case XQM: { i64 s = 0; for (int k = 0; k < 64; k += 8) s += (int)(int8_t)(r1 >> k) * (int)(int8_t)(r2 >> k); r = (u64)s; break; }
    case XQR: r = xqrq(r1, r2); break;
    default: fprintf(stderr, "pc=%lx\n", (long)a); die("不認得的指令");
  }
  if (w && i->rd) x[i->rd] = r;
  pc = npc; icount++;
}
static void reset_cpu(const char *fn) {
  memset(ram, 0, RAMSZ); memset(dirty, 0, NPG); nd = 0; memset(x, 0, sizeof x);
  pc = BASE; icount = 0; halted = 0; load_elf(fn);
}

/* ---------------------------------------------------------------- 切段檔 */
struct rec {               /* 一段的紀錄；後面接這一段開始前改變過的頁 */
  u64 id, op, part, nparts, n0, n1, pc0, pc1, x0[32], x1[32], ha, hb, nhash, ndelta; char tag[32];
};
static void hash_pages(const u32 *l, u32 n, u64 *a, u64 *b) {
  *a = *b = 0;
  for (u32 k = 0; k < n; k++) { const u64 *q = (u64 *)(ram + (u64)l[k] * PG); for (int i = 0; i < 512; i++) { *a += q[i]; *b += *a; } }
}
static int cmpu32(const void *a, const void *b) { return *(u32 *)a < *(u32 *)b ? -1 : *(u32 *)a > *(u32 *)b; }
static void copyfile(const char *s, const char *d) {
  FILE *a = fopen(s, "rb"), *b = fopen(d, "wb"); char t[65536]; size_t n; if (!a || !b) die("複製 ELF 失敗");
  while ((n = fread(t, 1, sizeof t, a))) fwrite(t, 1, n, b);
  fclose(a); fclose(b);
}

static int split(const char *fn, const char *dir, u64 tmax) {
  /* 第一遍：整個跑完，記錄 operator 邊界，並替太長的 operator 挑切點 */
  static u64 bp[MAXSL]; static int bop[MAXSL], bpart[MAXSL], bnp[MAXSL]; static char tag[256][32]; int nb = 0;
  reset_cpu(fn);
  u32 nh = (text_hi - text_lo) / 2 + 1;
  u64 *last = calloc(nh, 8), *maxg = calloc(nh, 8); u32 *cnt = calloc(nh, 4), *ep = calloc(nh, 4);
  u64 start = 0; int op = -1, inev = 0; u64 cut_pc[256], opn[257]; memset(cut_pc, 0, sizeof cut_pc);
  printf("第一遍：執行完整程式 (以下是程式自己的輸出)\n----------------------------------------\n");
  while (!halted) {
    if (pc == sym_begin) {
      if (op >= 255) die("operator 太多");
      op++; start = icount; opn[op] = icount; inev = 1;
      u64 t = x[11]; int k = 0; while (k < 31 && ram[t - BASE + k]) { tag[op][k] = ram[t - BASE + k]; k++; }
    }
    int endop = inev && (pc == sym_end);
    if (inev) {
      u32 h = (pc - text_lo) / 2;
      if (ep[h] != (u32)op + 1) { ep[h] = op + 1; cnt[h] = 1; maxg[h] = icount - start; }
      else { cnt[h]++; if (icount - last[h] > maxg[h]) maxg[h] = icount - last[h]; }
      last[h] = icount;
    }
    if (endop) {
      u64 len = icount - start; inev = 0; opn[op + 1] = icount;
      if (len > tmax) {
        u32 best = 0; u64 bg = ~0ULL; u32 bc = ~0u;
        for (u32 h = 0; h < nh; h++) if (ep[h] == (u32)op + 1 && cnt[h] >= 2 && cnt[h] <= MAXHEAD) {
          u64 g = maxg[h] > icount - last[h] ? maxg[h] : icount - last[h];
          int fit = g <= tmax, bfit = bg <= tmax;
          /* 終點靠「第一次再走到切點」判斷，所以切點每次出現都要切，不能合併 */
          if (fit && !bfit) ; else if (!fit && bfit) continue; else if (fit ? (cnt[h] > bc || (cnt[h] == bc && g >= bg)) : g >= bg) continue;
          best = h; bg = g; bc = cnt[h];
        }
        if (bg < len * 3 / 4) cut_pc[op] = text_lo + 2ULL * best;
      }
    }
    step();
  }
  printf("----------------------------------------\n程式結束，離開碼 %d (0 = BITEXACT)，共 %lu 條指令\n", exitcode, (unsigned long)icount);
  if (exitcode) die("程式沒有以 0 結束，不切段");
  int nop = op + 1; u64 total = icount; if (nop < 1) die("沒有看到任何 operator");

  /* 第二遍：找出每個切點的指令序號 */
  quiet = 1; reset_cpu(fn); op = -1;
  while (op < nop) {
    if (pc == sym_begin) { op++; if (nb >= MAXSL) die("段數太多"); bp[nb] = icount; bop[nb] = op; bpart[nb++] = 0; }
    else if (op >= 0 && icount == opn[nop]) break;
    else if (op >= 0 && cut_pc[op] && pc == cut_pc[op] && icount > opn[op]) { if (nb >= MAXSL) die("段數太多"); bp[nb] = icount; bop[nb] = op; bpart[nb] = bpart[nb - 1] + 1; nb++; }
    step();
  }
  bp[nb] = icount;
  for (int i = nb - 1, n = 0; i >= 0; i--) { if (!n) n = bpart[i] + 1; bnp[i] = n; if (!bpart[i]) n = 0; }

  /* 第三遍：在每個切點存狀態 */
  char pth[4096]; mkdir(dir, 0755);
  snprintf(pth, sizeof pth, "%s/prog.elf", dir); copyfile(fn, pth);
  snprintf(pth, sizeof pth, "%s/slices.dat", dir); FILE *f = fopen(pth, "wb"); if (!f) die("寫不進輸出資料夾");
  snprintf(pth, sizeof pth, "%s/slices.tsv", dir); FILE *t = fopen(pth, "w");
  fprintf(t, "#slice\top\ttag\tpart\tparts\tinstret\n");
  reset_cpu(fn); while (icount < bp[0]) step();
  u64 sum = 0, big = 0;
  for (int i = 0; i < nb; i++) {
    struct rec r; memset(&r, 0, sizeof r);
    step();                                     /* 切點那條指令 */
    r.id = i; r.op = bop[i]; r.part = bpart[i]; r.nparts = bnp[i]; memcpy(r.tag, tag[bop[i]], 32);
    r.n0 = icount; r.pc0 = pc; memcpy(r.x0, x, sizeof x);
    r.ndelta = nd; u32 nd0 = nd; u32 *dl = malloc(4 * (nd + 1)); uint8_t *dp = malloc((u64)nd * PG + 1);
    for (u32 k = 0; k < nd; k++) { dl[k] = dlist[k]; memcpy(dp + (u64)k * PG, ram + (u64)dlist[k] * PG, PG); dirty[dlist[k]] = 0; }
    nd = 0;
    while (icount < bp[i + 1]) step();
    r.n1 = icount; r.pc1 = pc; memcpy(r.x1, x, sizeof x);
    qsort(dlist, nd, 4, cmpu32); r.nhash = nd; hash_pages(dlist, nd, &r.ha, &r.hb);
    fwrite(&r, sizeof r, 1, f); fwrite(dl, 4, nd0, f); fwrite(dp, PG, nd0, f); fwrite(dlist, 4, nd, f);
    free(dl); free(dp);
    fprintf(t, "%d\t%d\t%s\t%d\t%d\t%lu\n", i, bop[i], r.tag, bpart[i], bnp[i], (unsigned long)(r.n1 - r.n0));
    sum += r.n1 - r.n0; if (r.n1 - r.n0 > big) big = r.n1 - r.n0;
  }
  if (fclose(f) || fclose(t)) die("寫檔失敗 (空間不足?)");
  snprintf(pth, sizeof pth, "%s/info.txt", dir); t = fopen(pth, "w");
  fprintf(t, "ops %d\nslices %d\nslice_instret %lu\ninvoke_span %lu\nprogram_instret %lu\n", nop, nb, (unsigned long)sum, (unsigned long)(bp[nb] - bp[0]), (unsigned long)total); fclose(t);
  printf("切成 %d 段 (%d 個 operator)，共 %lu 條指令，最長一段 %lu 條\n", nb, nop, (unsigned long)sum, (unsigned long)big);
  printf("每段少算切點的 1 條指令，合計 %d 條 (%.6f%%)\n", nb, 100.0 * nb / (double)(bp[nb] - bp[0]));
  return 0;
}

/* -------------------------------------------------------------- 產生 ELF */
static int mkelf(const char *dir, long id, const char *out) {
  char pth[4096]; snprintf(pth, sizeof pth, "%s/prog.elf", dir); memset(ram, 0, RAMSZ); load_elf(pth);
  snprintf(pth, sizeof pth, "%s/slices.dat", dir); FILE *f = fopen(pth, "rb"); if (!f) die("找不到 slices.dat");
  struct rec r; u32 *l = malloc(4 * NPG); u64 S = stack_top, P = S + 0x1000;
  for (;;) {
    if (fread(&r, sizeof r, 1, f) != 1) die("沒有這一段");
    if (r.ndelta && fread(l, 4, r.ndelta, f) != r.ndelta) die("slices.dat 壞了");
    for (u64 k = 0; k < r.ndelta; k++) if (fread(ram + (u64)l[k] * PG, PG, 1, f) != 1) die("slices.dat 壞了");
    if (r.nhash && fread(l, 4, r.nhash, f) != r.nhash) die("slices.dat 壞了");
    if ((long)r.id == id) break;
  }
  fclose(f);
  if (P + 0x3000 + 8 * r.nhash > BASE + RAMSZ) die("RAM 不夠放檢查碼");
  memcpy(ram + S - BASE, stub_bin, sizeof stub_bin);
  u64 *p = (u64 *)(ram + P - BASE);
  p[0] = r.pc0; p[1] = r.n0 - STUB_INSTRET; p[2] = r.pc1; p[3] = r.n1; p[4] = r.nhash; p[5] = r.ha; p[6] = r.hb; p[7] = tohost;
  memcpy(p + 8, r.x0, 256); p[74] = r.id; memcpy(p + 75, r.x1, 256);
  u64 *q = (u64 *)(ram + P + 0x3000 - BASE); for (u64 k = 0; k < r.nhash; k++) q[k] = BASE + (u64)l[k] * PG;
  uint16_t eb = 0x9002; memcpy(ram + r.pc1 - BASE, &eb, 2);              /* 終點換成 c.ebreak */
  i64 d = S - BASE; u32 j[2] = {0x297u | (u32)((d + 0x800) & 0xfffff000), 0x28067u | ((u32)(d & 0xfff) << 20)};
  memcpy(ram, j, 8);                                                     /* 重置向量：auipc t0; jr t0 */
  u64 len = P + 0x3000 + 8 * r.nhash - BASE; len = (len + 7) & ~7ULL;
  static const char shs[] = "\0.text\0.symtab\0.strtab\0.shstrtab", sts[] = "\0_start\0tohost\0slice_entry";
  Elf64_Sym sy[4]; memset(sy, 0, sizeof sy);
  sy[1].st_name = 1; sy[1].st_value = BASE; sy[2].st_name = 8; sy[2].st_value = tohost; sy[3].st_name = 15; sy[3].st_value = S;
  for (int i = 1; i < 4; i++) { sy[i].st_info = ELF64_ST_INFO(STB_GLOBAL, STT_NOTYPE); sy[i].st_shndx = 1; }
  Elf64_Ehdr e; memset(&e, 0, sizeof e); memcpy(e.e_ident, ELFMAG, 4); e.e_ident[4] = ELFCLASS64; e.e_ident[5] = ELFDATA2LSB; e.e_ident[6] = 1;
  e.e_type = ET_EXEC; e.e_machine = EM_RISCV; e.e_version = 1; e.e_entry = BASE; e.e_flags = 1; e.e_ehsize = sizeof e;
  e.e_phoff = sizeof e; e.e_phentsize = sizeof(Elf64_Phdr); e.e_phnum = 1; e.e_shentsize = sizeof(Elf64_Shdr); e.e_shnum = 5; e.e_shstrndx = 4;
  u64 o1 = 0x1000, o2 = o1 + len, o3 = o2 + sizeof sy, o4 = o3 + sizeof sts; e.e_shoff = (o4 + sizeof shs + 7) & ~7ULL;
  Elf64_Phdr ph = {PT_LOAD, PF_R | PF_W | PF_X, o1, BASE, BASE, len, len, 0x1000};
  Elf64_Shdr sh[5] = {{0}, {1, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR | SHF_WRITE, BASE, o1, len, 0, 0, 16, 0},
    {7, SHT_SYMTAB, 0, 0, o2, sizeof sy, 3, 1, 8, 24}, {15, SHT_STRTAB, 0, 0, o3, sizeof sts, 0, 0, 1, 0}, {23, SHT_STRTAB, 0, 0, o4, sizeof shs, 0, 0, 1, 0}};
  FILE *g = fopen(out, "wb"); if (!g) die("寫不出 ELF");
  fwrite(&e, sizeof e, 1, g); fwrite(&ph, sizeof ph, 1, g); fseek(g, o1, SEEK_SET); fwrite(ram, 1, len, g);
  fwrite(sy, sizeof sy, 1, g); fwrite(sts, sizeof sts, 1, g); fwrite(shs, sizeof shs, 1, g); fseek(g, e.e_shoff, SEEK_SET); fwrite(sh, sizeof sh, 1, g);
  if (fclose(g)) die("寫 ELF 失敗 (空間不足?)");
  return 0;
}

int main(int c, char **v) {
  ram = calloc(RAMSZ + 16, 1); dec = calloc(RAMSZ / 64, sizeof *dec); decd = calloc(RAMSZ / 64, 1); dirty = calloc(NPG + 1, 1); dlist = malloc(4 * (NPG + 1));
  if (!ram || !dec || !decd || !dirty || !dlist) die("記憶體不足");
  setvbuf(stdout, NULL, _IOLBF, 0);
  if (c >= 4 && !strcmp(v[1], "split")) return split(v[2], v[3], c > 4 ? strtoull(v[4], 0, 0) : 30000000ULL);
  if (c == 5 && !strcmp(v[1], "elf")) return mkelf(v[2], atol(v[3]), v[4]);
  fprintf(stderr, "用法: ckpt split PROG.elf OUTDIR [TMAX]\n      ckpt elf OUTDIR SLICE out.elf\n"); return 2;
}
