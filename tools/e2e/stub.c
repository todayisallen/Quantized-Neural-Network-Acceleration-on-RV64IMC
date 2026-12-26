/* stub.c - 結束時的檢查：終點 pc、31 個暫存器、這一段寫過的所有記憶體頁 */
typedef unsigned long u64;
struct param {
  u64 pc, instret, end_pc, end_instret, npages, hash_a, hash_b, tohost;
  u64 x0[32];              /*  64: 起點暫存器 */
  u64 save[32];            /* 320: 終點實際值 */
  u64 cyc, ins;            /* 576, 584 */
  u64 id;                  /* 592 */
  u64 x1[32];              /* 600: 終點期望值 */
};
static void pc_(struct param *p, char c) { *(volatile u64 *)p->tohost = (0x0101UL << 48) | (unsigned char)c; }
static void dec(struct param *p, u64 v) {
  char b[24]; int n = 0;
  do { b[n++] = '0' + v % 10; v /= 10; } while (v);
  while (n) pc_(p, b[--n]);
}
static void field(struct param *p, char k, u64 v) { pc_(p, ' '); pc_(p, k); pc_(p, '='); dec(p, v); }
void check(struct param *p, u64 cause, u64 epc) {
  u64 bad = 0, a = 0, b = 0;
  p->ins -= 4;                 /* handler 讀 minstret 之前自己執行的 4 條 */
  if (cause != 3 || epc != p->end_pc) bad |= 1;
  for (int i = 1; i < 32; i++) if (p->save[i] != p->x1[i]) bad |= 2;
  const u64 *pg = (const u64 *)((char *)p + 0x3000);
  for (u64 k = 0; k < p->npages; k++) {
    const u64 *q = (const u64 *)pg[k], *e = q + 512;
    for (; q < e; q += 4) { a += q[0]; b += a; a += q[1]; b += a; a += q[2]; b += a; a += q[3]; b += a; }
  }
  if (a != p->hash_a || b != p->hash_b) bad |= 4;
  if (p->ins != p->end_instret) bad |= 8;
  /* SLICE i=<編號> c=<cycle> n=<指令數> d=<minstret 與預期的差> e=<錯誤碼, 0 = 全部一致> */
  pc_(p, '\n'); pc_(p, 'S'); pc_(p, 'L'); pc_(p, 'I'); pc_(p, 'C'); pc_(p, 'E');
  field(p, 'i', p->id); field(p, 'c', p->cyc); field(p, 'n', p->ins - p->instret - 33);  /* 33 = stub 設定 minstret 之後的指令 */
  field(p, 'd', p->ins - p->end_instret + 1000); field(p, 'e', bad);
  if (bad & 1) { field(p, 'm', cause); field(p, 'p', epc); field(p, 'P', p->end_pc); }
  if (bad & 2) for (int i = 1; i < 32; i++) if (p->save[i] != p->x1[i]) field(p, 'x', i);
  pc_(p, '\n');
  *(volatile u64 *)p->tohost = bad ? (bad << 1) | 1 : 1;
  for (;;) ;
}
