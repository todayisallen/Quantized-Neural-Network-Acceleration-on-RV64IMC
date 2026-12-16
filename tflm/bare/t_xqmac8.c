/* t_xqmac8.c — 單獨驗 xqmac8 指令，不牽涉 TFLM。
 *
 * 跟 t_console.c 一樣刻意自給自足：把「指令對不對」跟「kernel 用得對不對」
 * 分開。兩個未知放在一起除錯會很痛苦。
 *
 * 建置（用 tests/env/link.ld，那份已經驗證過）：
 *   cd ~/ca-project/repo/tflm/bare
 *   $HOME/ca-project/riscv-medany/bin/riscv64-unknown-elf-gcc \
 *     -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany \
 *     -O2 -nostdlib -nostartfiles -ffreestanding \
 *     -T ../../tests/env/link.ld t_xqmac8.c -o /tmp/t_xqmac8
 *
 * 執行（先用新建的 spike，不要用已安裝的）：
 *   ~/ca-project/work/riscv-isa-sim/build-xqmac8/spike \
 *     --isa=rv64imc_zicsr -m64 /tmp/t_xqmac8 </dev/null
 *   echo "exit=$?"
 *
 * 離開碼：0 = 全部通過，n = 失敗 n 項（上限 100）。
 *
 * 在 CV-Wally 的 RTL 上跑（加 -DPLAT_WALLY）：
 *   riscv64-unknown-elf-gcc -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany \
 *     -O2 -nostdlib -nostartfiles -ffreestanding -DPLAT_WALLY \
 *     -T ../../tests/env/link.ld t_xqmac8.c -o t_xqmac8.elf
 *   wsim rv64gc $PWD/t_xqmac8.elf --sim vcs
 * Wally 的 testbench 印字時不會把 tohost 清回 0，所以 PLAT_WALLY 時
 * putchar 不等待（與 bare/main_bare.cc 相同的處理）。
 *
 * 失敗的意義：
 *   illegal instruction          -> riscv.mk.in 的指令清單漏了 xqmac8，
 *                                   或 MATCH/MASK 打錯
 *   NOACC 失敗                   -> 實作還在讀 rd 做累加（舊語意），
 *                                   或 inline asm 的約束寫錯
 *   LANE 失敗                    -> lane 抽取的順序或符號擴展錯
 *   SIGN 失敗                    -> 遮罩與轉型的順序錯（要先遮再轉 int8）
 *   RANDOM 失敗但 directed 全過   -> 某個值域邊界沒處理，看印出的第一個反例
 */

#include <stdint.h>

/* ------------------------------------------------------------------ HTIF */

volatile uint64_t tohost   __attribute__((section(".tohost"))) = 0;
volatile uint64_t fromhost __attribute__((section(".tohost"))) = 0;

static void htif_send(uint64_t dev, uint64_t cmd, uint64_t payload) {
    tohost = (dev << 56) | (cmd << 48) | (payload & 0xffffffffffffULL);
    /* 等 tohost 歸零，不是等 fromhost —— bcd_t::handle_write 不呼叫
       respond()，等 fromhost 會永遠等下去。 */
#ifndef PLAT_WALLY
    while (tohost != 0) { }
#endif
}

static void putc_(char c) { htif_send(1, 1, (uint64_t)(uint8_t)c); }

static void puts_(const char *s) { for (; *s; ++s) putc_(*s); }

static void put_i64(int64_t v) {
    char buf[24];
    int n = 0;
    if (v < 0) { putc_('-'); }
    uint64_t u = (v < 0) ? (uint64_t)(-(v + 1)) + 1u : (uint64_t)v;
    do { buf[n++] = (char)('0' + (u % 10u)); u /= 10u; } while (u);
    while (n) putc_(buf[--n]);
}

static void put_hex64(uint64_t u) {
    puts_("0x");
    for (int i = 15; i >= 0; --i) {
        unsigned d = (unsigned)((u >> (4 * i)) & 0xf);
        putc_((char)(d < 10 ? '0' + d : 'a' + d - 10));
    }
}

/* ------------------------------------------------------------- 被測指令 */

/* xqmac8 不累加：rd = Σ sext8(rs1[i]) * sext8(rs2[i])，只讀 rs1、rs2。
   刻意用與 app/conv_xq.cc 完全相同的 inline asm 寫法（"=r" 代表只寫）。 */
static inline int64_t xqmac8(uint64_t a, uint64_t b) {
    int64_t r;
    __asm__ volatile(".insn r 0x0b, 1, 0, %0, %1, %2"
                     : "=r"(r) : "r"(a), "r"(b));
    return r;
}

/* 讓 rd 在執行前先放一個任意值（"+r"），用來驗證那個值被忽略。 */
static inline int64_t xqmac8_dirty_rd(int64_t rd_before, uint64_t a, uint64_t b) {
    __asm__ volatile(".insn r 0x0b, 1, 0, %0, %1, %2"
                     : "+r"(rd_before) : "r"(a), "r"(b));
    return rd_before;
}

/* 純量參考實作。xqmac8 必須與這個逐位元相同。 */
static int64_t ref(uint64_t a, uint64_t b) {
    int64_t s = 0;
    for (int i = 0; i < 8; ++i) {
        int32_t x = (int8_t)(uint8_t)(a >> (8 * i));
        int32_t y = (int8_t)(uint8_t)(b >> (8 * i));
        s += (int64_t)x * (int64_t)y;
    }
    return s;
}

/* lane i 放在 bits [8i+7 : 8i] */
static uint64_t pack(const int8_t v[8]) {
    uint64_t r = 0;
    for (int i = 0; i < 8; ++i)
        r |= ((uint64_t)(uint8_t)v[i]) << (8 * i);
    return r;
}

static uint64_t splat(int8_t x) {
    int8_t v[8];
    for (int i = 0; i < 8; ++i) v[i] = x;
    return pack(v);
}

/* --------------------------------------------------------------- 計分板 */

static int g_fail = 0;
static int g_pass = 0;

static void check(const char *tag, int64_t got, int64_t want,
                  uint64_t a, uint64_t b) {
    if (got == want) {
        ++g_pass;
        return;
    }
    ++g_fail;
    puts_("  FAIL ");
    puts_(tag);
    puts_("  got=");   put_i64(got);
    puts_("  want=");  put_i64(want);
    puts_("\n       rs1="); put_hex64(a);
    puts_(" rs2=");         put_hex64(b);
    putc_('\n');
}

/* ------------------------------------------------------ directed 測試 */

static void directed(void) {
    puts_("-- directed --\n");

    /* 1. 零 */
    check("ZERO", xqmac8(0, 0), 0, 0, 0);

    /* 2. 單一 lane */
    {
        int8_t a[8] = {1,0,0,0,0,0,0,0};
        int8_t b[8] = {1,0,0,0,0,0,0,0};
        check("UNIT", xqmac8(pack(a), pack(b)), 1, pack(a), pack(b));
    }

    /* 3. 全 1 */
    check("ONES", xqmac8(splat(1), splat(1)), 8, splat(1), splat(1));

    /* 4. 正負相消 —— 若符號擴展錯，這個會變成很大的正數 */
    {
        int8_t a[8] = {1,-1,1,-1,1,-1,1,-1};
        uint64_t pa = pack(a), pb = splat(1);
        check("CANCEL", xqmac8(pa, pb), 0, pa, pb);
    }

    /* 5. 負 x 負 = 正 */
    check("NEGNEG", xqmac8(splat(-1), splat(-1)), 8,
          splat(-1), splat(-1));

    /* 6. 最大正積 127*127*8 */
    check("MAXPOS", xqmac8(splat(127), splat(127)), 129032,
          splat(127), splat(127));

    /* 7. 最小積 -128*127*8 */
    check("MINNEG", xqmac8(splat(-128), splat(127)), -130048,
          splat(-128), splat(127));

    /* 8. -128 * -128 —— 模型不會產生（權重對稱量化不會是 -128），
          但硬體必須對整個 int8 值域正確。 */
    check("M128SQ", xqmac8(splat(-128), splat(-128)), 131072,
          splat(-128), splat(-128));

    /* 9. lane 對應關係 —— 這組才抓得到「lane 順序顛倒」。
          對稱的測資（全 1、全 127）即使順序錯也會通過。 */
    {
        int8_t a[8] = {1,2,3,4,5,6,7,8};
        uint64_t pa = pack(a);
        for (int i = 0; i < 8; ++i) {
            int8_t b[8] = {0,0,0,0,0,0,0,0};
            b[i] = 1;
            uint64_t pb = pack(b);
            check("LANE", xqmac8(pa, pb), (int64_t)(i + 1), pa, pb);
        }
        /* 全部 lane 一起：1+2+...+8 = 36 */
        check("LANESUM", xqmac8(pa, splat(1)), 36, pa, splat(1));
    }

    /* 10. 符號擴展：0x80 這個 byte 必須被當成 -128，不是 +128 */
    {
        int8_t a[8] = {-128,0,0,0,0,0,0,0};
        int8_t b[8] = {1,0,0,0,0,0,0,0};
        uint64_t pa = pack(a), pb = pack(b);
        check("SIGN", xqmac8(pa, pb), -128, pa, pb);
    }

    /* 11. 不累加 —— rd 原本的值必須被忽略。
           實作若還寫成 rd += ...（舊語意），只有這幾項會抓到。 */
    check("NOACC", xqmac8_dirty_rd(5, splat(1), splat(1)), 8,
          splat(1), splat(1));
    check("NOACCNEG", xqmac8_dirty_rd(-100, splat(2), splat(3)), 48,
          splat(2), splat(3));
    check("NOACCBIG", xqmac8_dirty_rd((int64_t)2147483647, splat(1), splat(1)),
          8, splat(1), splat(1));

    /* 12. 全 1 權重向量 = 求和。conv_xq.cc 用 xqmac8(w8, 0x0101..01)
           現算 Σw，這裡直接驗那個用法。 */
    {
        int8_t a[8] = {-128, 127, -1, 0, 1, 5, -7, 100};
        uint64_t pa = pack(a);
        check("SUMONES", xqmac8(pa, splat(1)), 97, pa, splat(1));
    }

    /* 12c. 8 個 lane 的加總不能用 int16 做。
            單一乘積的範圍是 [-16256, +16384]，int16 裝得下（所以每個
            lane 的乘法器只要 16 位元）；但 8 個加總是 [-130048, +131072]，
            int16 會溢位。這一項把兩者分開。 */
    check("SUM16", xqmac8(splat(127), splat(126)), 128016,
          splat(127), splat(126));

    /* 13. rd = x0：寫入必須被丟棄，而且不能影響後續 */
    {
        uint64_t a = splat(127), b = splat(127);
        __asm__ volatile(".insn r 0x0b, 1, 0, x0, %0, %1" :: "r"(a), "r"(b));
        int64_t z;
        __asm__ volatile("mv %0, x0" : "=r"(z));
        check("RDZERO", z, 0, a, b);
    }

    /* 14. kernel 的用法：xqmac8 + 一般加法累加，K=1152 的最壞情形是 144 次
           （這裡做 144 次 -128*-128，= 144 * 131072） */
    {
        int64_t acc = 0;
        for (int i = 0; i < 144; ++i)
            acc += xqmac8(splat(-128), splat(-128));
        check("NOOVF", acc, (int64_t)144 * 131072,
              splat(-128), splat(-128));
    }
}

/* ---------------------------------------------------- randomized 測試 */

static uint64_t g_s = 0x243f6a8885a308d3ull;

static uint64_t rnd(void) {
    /* xorshift64*，不需要 libc */
    g_s ^= g_s >> 12;
    g_s ^= g_s << 25;
    g_s ^= g_s >> 27;
    return g_s * 2685821657736338717ull;
}

/* 均勻隨機幾乎碰不到值域端點，所以刻意偏向邊界 */
static int8_t rnd_lane(void) {
    uint64_t r = rnd();
    if ((r & 3) == 0) {
        static const int8_t edge[6] = {-128, -127, -1, 0, 1, 127};
        return edge[(r >> 8) % 6u];
    }
    return (int8_t)(uint8_t)(r >> 16);
}

static uint64_t rnd_word(void) {
    int8_t v[8];
    for (int i = 0; i < 8; ++i) v[i] = rnd_lane();
    return pack(v);
}

static void randomized(int n) {
    puts_("-- randomized x");
    put_i64(n);
    puts_(" --\n");
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        uint64_t a = rnd_word(), b = rnd_word();
        int64_t acc0 = (int64_t)rnd();          /* rd 的任意舊值，必須被忽略 */
        int64_t got = xqmac8_dirty_rd(acc0, a, b);
        int64_t want = ref(a, b);
        if (got != want) {
            if (bad < 3) {                      /* 只印前 3 個反例 */
                puts_("  FAIL RANDOM #");
                put_i64(i);
                puts_("  got="); put_i64(got);
                puts_("  want="); put_i64(want);
                puts_("\n       rs1="); put_hex64(a);
                puts_(" rs2=");         put_hex64(b);
                puts_(" acc=");         put_i64(acc0);
                putc_('\n');
            }
            ++bad;
            ++g_fail;
        } else {
            ++g_pass;
        }
    }
    if (bad) {
        puts_("  共 ");
        put_i64(bad);
        puts_(" 組不符\n");
    }
}

/* ------------------------------------------------------------------ main */

void cmain(void) {
    /* 沒有 crt0，.bss 不會被清零；Wally 的 RAM 初值不保證是 0 */
    g_pass = 0;
    g_fail = 0;

    puts_("=== t_xqmac8 ===\n");

    directed();
    randomized(10000);

    puts_("\npass=");
    put_i64(g_pass);
    puts_("  fail=");
    put_i64(g_fail);
    putc_('\n');
    puts_(g_fail ? "FAILED\n" : "ALL OK\n");

    int code = g_fail > 100 ? 100 : g_fail;
    tohost = ((uint64_t)(code & 0x7f) << 1) | 1;
    for (;;) { }
}

__attribute__((naked, section(".text.init")))
void _start(void) {
    __asm__ volatile("la sp, _stack_top\n\tj cmain");
}