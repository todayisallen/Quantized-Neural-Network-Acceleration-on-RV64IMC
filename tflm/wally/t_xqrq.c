/* t_xqrq.c — 在 CV-Wally RTL 上驗 xqrq 指令（不牽涉 TFLM）。
 *
 * 案例與 bare/t_xqrq.cc 相同：同一組 directed（37 筆）、同一個亂數產生器
 * 與種子、同樣的取值分布（10000 筆）。另外多 2 筆 MULTMIN（見 directed()），
 * 所以 directed 共 39 筆。
 *
 * 差別在 golden：bare/t_xqrq.cc 直接呼叫 TFLM 的
 * MultiplyByQuantizedMultiplier，需要 C++ 與 TFLM 標頭；這裡為了跟
 * t_xqmac8.c 一樣用一行 gcc 就能編，golden 改用 Spike riscv/insns/xqrq.h
 * 的逐行轉錄。Spike 的實作已經用 bare/t_xqrq.cc 對 TFLM 驗過
 * （10037 筆全過），所以這裡等於間接對 TFLM。
 *
 * 建置與執行：
 *   riscv64-unknown-elf-gcc -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany \
 *     -O2 -nostdlib -nostartfiles -ffreestanding \
 *     -fno-tree-loop-distribute-patterns -DPLAT_WALLY \
 *     -T ~/ca-project/repo/tests/env/link.ld t_xqrq.c -o t_xqrq.elf
 *   wsim rv64gc $PWD/t_xqrq.elf --sim vcs
 *
 * 不加 -DPLAT_WALLY 就是 Spike 版（putchar 會等 tohost 歸零）。
 *
 * 期望：pass=10039 fail=0，ALL OK。離開碼 = 失敗數（上限 100）。
 *
 * 失敗的意義（印出的案例名）：
 *   DBLROUND* / rand  -> 捨入或 acc<<left 沒有 int32 環繞
 *   TRUNCDIV*         -> SRDHM 不是往零截斷
 *   OFFWRAP*          -> offset 相加不是 int32 環繞
 *   INT32SAT*         -> 中間結果超出 int32 的處理
 *   MULTMIN*          -> x = mult = INT32_MIN 的特例（溢位偵測）
 *   DESCPACK*         -> 欄位解碼的位置錯
 *   SHIFTMIN/SHIFTMAX -> shift 邊界（right = 31 / left = 30）
 */

#include <stdint.h>

/* ------------------------------------------------------------------ HTIF */

volatile uint64_t tohost   __attribute__((section(".tohost"))) = 0;
volatile uint64_t fromhost __attribute__((section(".tohost"))) = 0;

static void htif_send(uint64_t dev, uint64_t cmd, uint64_t payload) {
    tohost = (dev << 56) | (cmd << 48) | (payload & 0xffffffffffffULL);
#ifndef PLAT_WALLY
    /* Spike：等 tohost 歸零。Wally 的 testbench 不會清它，所以不等。 */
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

/* ------------------------------------------------------------ 打包 / 指令 */

static uint64_t pack(int32_t mult, int32_t shift, int32_t off, int32_t lo, int32_t hi) {
    return ((uint64_t)(uint32_t)mult << 32) |
           ((uint64_t)(uint8_t)(int8_t)shift << 24) |
           ((uint64_t)(uint8_t)(int8_t)off << 16) |
           ((uint64_t)(uint8_t)(int8_t)lo << 8) |
           ((uint64_t)(uint8_t)(int8_t)hi);
}

/* 與 app/xqrq.h 的 xqrq_apply 相同的 inline asm */
static inline int32_t xqrq(int32_t acc, uint64_t desc) {
    int64_t out;
    __asm__(".insn r 0x0b, 2, 0, %0, %1, %2"
            : "=r"(out)
            : "r"((int64_t)acc), "r"(desc));
    return (int32_t)out;
}

/* ------------------------------------------------------------------ golden */
/* Spike riscv/insns/xqrq.h 的逐行轉錄（gemmlowp 雙次捨入）。 */

static int32_t golden(int32_t acc, uint64_t d) {
    const int32_t mult = (int32_t)(uint32_t)(d >> 32);
    const int32_t shift = (int8_t)((d >> 24) & 0xff);
    const int32_t off = (int8_t)((d >> 16) & 0xff);
    const int32_t lo = (int8_t)((d >> 8) & 0xff);
    const int32_t hi = (int8_t)(d & 0xff);

    const int left = shift > 0 ? shift : 0;
    const int right = shift > 0 ? 0 : -shift;

    const int32_t x = (int32_t)((uint32_t)acc << left);       /* int32 環繞 */

    const int64_t ab = (int64_t)x * (int64_t)mult;
    const int32_t nudge = (ab >= 0) ? (1 << 30) : (1 - (1 << 30));
    int32_t v = (int32_t)((ab + (int64_t)nudge) / (int64_t)(1LL << 31));  /* 往零截斷 */
    if (x == (-2147483647 - 1) && mult == (-2147483647 - 1)) v = 2147483647;

    if (right > 0) {
        const int32_t mask = (int32_t)((1LL << right) - 1);
        const int32_t rem = v & mask;
        const int32_t thr = (mask >> 1) + (v < 0 ? 1 : 0);
        v = (v >> right) + (rem > thr ? 1 : 0);
    }

    int32_t out = (int32_t)((uint32_t)v + (uint32_t)off);      /* int32 環繞 */
    if (out < lo) out = lo;
    if (out > hi) out = hi;
    return out;
}

/* ------------------------------------------------------------------ 檢查 */

static long g_pass, g_fail;

static void check(const char *name, int32_t acc, int32_t mult, int32_t shift,
                  int32_t off, int32_t lo, int32_t hi) {
    const uint64_t d = pack(mult, shift, off, lo, hi);
    const int32_t want = golden(acc, d);
    const int32_t got = xqrq(acc, d);
    if (got == want) { ++g_pass; return; }
    ++g_fail;
    if (g_fail <= 20) {
        puts_("  FAIL "); puts_(name);
        puts_(" acc=");   put_i64(acc);
        puts_(" mult=");  put_i64(mult);
        puts_(" shift="); put_i64(shift);
        puts_(" off=");   put_i64(off);
        puts_(" lo=");    put_i64(lo);
        puts_(" hi=");    put_i64(hi);
        puts_("\n       want="); put_i64(want);
        puts_(" got=");          put_i64(got);
        putc_('\n');
    }
}

/* ---------------------------------------------------------------- directed */
/* 與 bare/t_xqrq.cc 的 directed() 相同，說明見該檔。 */

static void directed(void) {
    const int32_t M30 = 1 << 30;
    const int32_t MMAX = 2147483647;
    const int32_t AMIN = -2147483647 - 1;

    check("ZERO", 0, M30, 0, 0, -128, 127);
    check("OFFONLY", 0, M30, 0, 37, -128, 127);
    check("ONE", 2, M30, 0, 0, -128, 127);

    check("HALF", 3, M30, 0, 0, -128, 127);
    check("HALFNEG", -3, M30, 0, 0, -128, 127);
    check("HALF2", 1, M30, 0, 0, -128, 127);
    check("HALF2NEG", -1, M30, 0, 0, -128, 127);

    check("DBLROUND1", 2147483647, 1410351355, 20, -38, 69, 119);
    check("DBLROUND2", AMIN, M30, -31, 60, -23, 117);
    check("DBLROUND3", AMIN, 2128109924, 27, 86, -59, 102);
    check("DBLROUND4", 1592655855, MMAX, 4, -124, -101, 80);

    check("OFFWRAP1", AMIN, MMAX, 0, -71, -65, 6);
    check("OFFWRAP2", MMAX, MMAX, 0, 17, 48, 108);
    check("OFFWRAP3", 2, MMAX, 30, -37, -99, -89);

    check("TRUNCDIV", -1, 1, 0, 0, -128, 127);
    check("TRUNCDIV2", -3, 1, 0, 0, -128, 127);
    check("TRUNCDIV3", -1, 3, 0, 0, -128, 127);

    check("SHIFTPOS", 7, M30, 5, 0, -128, 127);
    check("SHIFTNEG", 100000, M30, -14, 0, -128, 127);
    check("SHIFTMIN", 1000000, M30, -31, 0, -128, 127);
    check("SHIFTMAX", 1, M30, 30, 0, -128, 127);

    check("MULTMAX", 1000, MMAX, -20, 0, -128, 127);
    check("MULT1", 12345, 1, 0, 0, -128, 127);
    check("ACCMAX", MMAX, M30, -24, 0, -128, 127);
    check("ACCMIN", AMIN, M30, -24, 0, -128, 127);

    check("INT32SAT", MMAX, MMAX, 0, 0, -128, 127);
    check("INT32SATN", AMIN, MMAX, 0, 0, -128, 127);
    /* 只在這支 RTL 測試：x = mult = INT32_MIN 是 SRDHM 唯一會溢位的輸入，
       Spike 與 gemmlowp 都特判成 INT32_MAX。TFLM 的 multiplier 不會是負數，
       bare/t_xqrq.cc 沒有這兩筆，但硬體要照語意做。 */
    check("MULTMIN", AMIN, AMIN, 0, 0, -128, 127);
    check("MULTMIN2", 1 << 30, AMIN, 1, 0, -128, 127);   /* x = (1<<30)<<1 環繞成 INT32_MIN */

    check("CLAMPHI", 1000, M30, 0, 0, -128, 127);
    check("CLAMPLO", -1000, M30, 0, 0, -128, 127);

    check("OFFMAX", 0, M30, 0, 127, -128, 127);
    check("OFFMIN", 0, M30, 0, -128, -128, 127);

    check("RELU6", 50000, 1234567890, -18, -128, -128, 127);
    check("RELU6B", -50000, 1234567890, -18, -128, -128, 127);

    check("NARROW", 1000, M30, 0, 0, -10, 10);
    check("LOEQHI", 1000, M30, 0, 0, 5, 5);

    check("DESCPACK", 777, 0x12345678, -7, 0x1A, -0x40, 0x5B);
    check("DESCPACK2", -777, 0x7EDCBA98, 11, -0x33, -0x7F, 0x7E);
}

/* -------------------------------------------------------------- randomized */
/* 與 bare/t_xqrq.cc 相同的 xorshift64* 與種子，所以跑的是同一組 10000 筆。 */

static uint64_t g_s;

static uint64_t rnd(void) {
    g_s ^= g_s >> 12;
    g_s ^= g_s << 25;
    g_s ^= g_s >> 27;
    return g_s * 0x2545F4914F6CDD1Dull;
}

static int32_t rnd_acc(void) {
    switch (rnd() % 8) {
        case 0: return 0;
        case 1: return (int32_t)(rnd() % 5) - 2;
        case 2: return 2147483647;
        case 3: return -2147483647 - 1;
        case 4: return (int32_t)(rnd() % 2001) - 1000;
        default: return (int32_t)(uint32_t)rnd();
    }
}

static int32_t rnd_mult(void) {
    switch (rnd() % 4) {
        case 0: return 1 << 30;
        case 1: return 2147483647;
        default: return (int32_t)((1u << 30) + (uint32_t)(rnd() % (1u << 30)));
    }
}

static void randomized(long n) {
    for (long i = 0; i < n; ++i) {
        const int32_t acc = rnd_acc();
        const int32_t mult = rnd_mult();
        const int32_t shift = (int32_t)(rnd() % 62) - 31;  /* [-31, 30] */
        const int32_t off = (int32_t)(rnd() % 256) - 128;
        int32_t lo = (int32_t)(rnd() % 256) - 128;
        int32_t hi = (int32_t)(rnd() % 256) - 128;
        if (lo > hi) { const int32_t t = lo; lo = hi; hi = t; }
        check("rand", acc, mult, shift, off, lo, hi);
    }
}

/* ------------------------------------------------------------------ main */

void cmain(void) {
    /* 沒有 crt0，.bss/.data 的初值要自己設 */
    g_pass = 0;
    g_fail = 0;
    g_s = 0x9E3779B97F4A7C15ull;

    puts_("=== t_xqrq (RTL) ===\n");

    directed();
    const long d_pass = g_pass, d_fail = g_fail;
    puts_("directed:   pass="); put_i64(d_pass);
    puts_(" fail=");            put_i64(d_fail); putc_('\n');

    randomized(10000);
    puts_("randomized: pass="); put_i64(g_pass - d_pass);
    puts_(" fail=");            put_i64(g_fail - d_fail); putc_('\n');

    puts_("\npass="); put_i64(g_pass);
    puts_("  fail="); put_i64(g_fail);
    putc_('\n');
    puts_(g_fail ? "FAILED\n" : "ALL OK\n");

    int code = g_fail > 100 ? 100 : (int)g_fail;
    tohost = ((uint64_t)(code & 0x7f) << 1) | 1;
    for (;;) { }
}

__attribute__((naked, section(".text.init")))
void _start(void) {
    __asm__ volatile("la sp, _stack_top\n\tj cmain");
}
