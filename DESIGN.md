# 設計文件

本檔記錄兩條自訂指令的 ISA 定義、在 CV-Wally 上的微架構實作，以及主要的設計取捨。量測數字見 `tflm/results/rtl_results.md`，重現步驟見 `EXPERIMENTS.md`。

---

## 1. 指令編碼

兩條指令都用 RISC-V 保留給自訂擴充的 **custom-0** opcode（`0x0b`），R-type 格式：

```
 31      25 24  20 19  15 14  12 11   7 6      0
+----------+------+------+------+------+--------+
| funct7=0 | rs2  | rs1  |funct3|  rd  | 0001011|
+----------+------+------+------+------+--------+
```

| funct3 | 指令 | 用途 |
|---|---|---|
| 000 | `xqtest` | `rd = rs1 + rs2`，只用來驗證 decoder 到 MDU 的接線 |
| 001 | `xqmac8` | 8 路 int8 點積 |
| 010 | `xqrq` | 再量化（requantize） |

C 程式用 inline assembly 產生：

```c
__asm__(".insn r 0x0b, 1, 0, %0, %1, %2" : "=r"(rd) : "r"(rs1), "r"(rs2));   // xqmac8
__asm__(".insn r 0x0b, 2, 0, %0, %1, %2" : "=r"(rd) : "r"(rs1), "r"(rs2));   // xqrq
```

只在 RV64 且有乘法器（`ZMMUL_SUPPORTED`）的配置下合法；其他配置照樣當成 illegal instruction。

---

## 2. xqmac8

### 2.1 語意

$$rd = \sum_{i=0}^{7} \text{sext}_8(rs1[8i+7:8i]) \times \text{sext}_8(rs2[8i+7:8i])$$

- rs1、rs2 各裝 8 個 int8（activation 與 weight）。
- 結果寫入 rd，**不累加**：只讀 rs1、rs2 兩個來源暫存器。
- 每個乘積在 −16,256 到 +16,384 之間（16 bit），8 個相加在 −130,048 到 +131,072 之間，需要 19 bit；結果 sign-extend 到 64 bit。
- 累加由下一條一般的 `add` 完成，累加器就是 64 bit 的整數暫存器，不會溢位。

### 2.2 為什麼不累加

課程範例是 `acc += Σ a·w`，但累加版要讀 rs1、rs2、rd 三個暫存器。Wally 的整數暫存器檔只有兩個讀取埠，加第三個埠會改動暫存器檔、forwarding 與 hazard 邏輯。改成不累加之後：

- 指令就是一般的 R-type，pipeline 控制完全不用改。
- 代價是每 8 個 MAC 多一條 `add`。1×1 conv 內層迴圈因此是 9 條指令處理 8 個 MAC（見 §4.3）。

### 2.3 使用位置

只用在 1×1 conv：NHWC 排列下 input channel 在記憶體中連續，一次 64 bit load 拿到 8 個 activation；模型中所有 1×1 layer 的 input channel 數都是 8 的倍數，不需要尾端處理。depthwise conv 不沿 channel 加總，不能用。

移除 zero-point hoisting 之後，每個輸出需要 `Σ(a + z)·w = Σa·w + z·Σw`。`Σw` 也用 xqmac8 算：`xqmac8(w, 0x0101010101010101)`。所以 1×1 conv 的 xqmac8 次數是 MAC 數 ÷ 8 的兩倍。

---

## 3. xqrq

### 3.1 語意

把 int32 累加值轉回 int8，對應 TFLM 的 `MultiplyByQuantizedMultiplier`（gemmlowp 雙次捨入）加上 zero-point 與 clamp，結果與 TFLM 位元一致。

- `rs1[31:0]`：int32 累加值 `acc`
- `rs2`：descriptor，每層打包一次、每個輸出 channel 一個

```
 63            32 31   24 23   16 15    8 7     0
+----------------+-------+-------+-------+-------+
|   multiplier   | shift | offset|  min  |  max  |
|    (int32)     | (int8)| (int8)| (int8)| (int8)|
+----------------+-------+-------+-------+-------+
```

運算步驟（`left = max(shift, 0)`、`right = max(−shift, 0)`）：

1. `x = int32(acc << left)`（int32 環繞）
2. `v = SaturatingRoundingDoublingHighMul(x, multiplier)`
3. `v = RoundingDivideByPOT(v, right)`
4. `v = int32(v + offset)`（int32 環繞）
5. `rd = sext64(clamp(v, min, max))`（先 min 再 max）

shift 定義在 [−31, 30]，也就是 TFLM 會產生的範圍。

### 3.2 使用位置

1×1 conv 與 depthwise conv 的每個輸出元素（stem conv 仍用 TFLM 參考實作）。

---

## 4. CV-Wally 上的實作

### 4.1 整體做法：放進 MDU

Wally 是 5 級 in-order pipeline（F D E M W）。乘除法單元（MDU）本來就是「E 階段算一半、M 階段算完、W 階段寫回」的兩級結構，也已經有處理相依的 stall 機制。兩條自訂指令都放進 MDU，decoder 把它們當成乘法指令處理：

- **Decoder**（`src/ieu/controller.sv`）：custom-0 給和 `mul`/`div` 完全相同的 24 bit 控制訊號，其中 `MDUD = 1`、`ResultSrcD = 011`（W 階段選 MDU 結果）。另外產生 `XqD`，打一拍成 `XqE` 送到 MDU，讓 MDU 知道這是 xq 指令（funct3 = 001/010 會和 `mulh`/`mulhsu` 撞）。
- **Hazard**：原本的 `MDUStallD = MDUE & MatchDE` 自動適用。下一條指令馬上用到結果時停 1 cycle，之後從 W 階段 forward。**hazard unit 沒有修改。**
- **MDU**（`src/mdu/mdu.sv`）：`XqM = 1` 時輸出 `xqunit` 的結果，否則照原本的 mul/div。

改動的檔案：

| 檔案 | 改動 |
|---|---|
| `src/ieu/controller.sv` | 解 custom-0、產生 `XqE` |
| `src/ieu/ieu.sv`、`src/wally/wallypipelinedcore.sv` | 把 `XqE` 接到 MDU |
| `src/mdu/mdu.sv` | 例化 `xqunit`、乘法器運算元多工、結果選擇 |
| `src/mdu/mul.sv` | 加一個 `XqRoundE` 輸入（見 §4.4） |
| `src/mdu/xqunit.sv`（新） | xqtest、xqmac8、xqrq 的資料路徑 |

### 4.2 xqmac8 資料路徑

```
        E 階段                          M 階段
rs1 ─┬─ 8 個有號 8×8 乘法器 ─ [16b ×8] ─ 三層加法樹 ─ sext ─→ XqResultM
rs2 ─┘                                  (17b → 18b → 19b)
```

- E 階段：8 個獨立的有號乘法器，乘積各存進 16 bit 暫存器。
- M 階段：兩兩相加的加法樹，3 層加完，每層多 1 bit。
- latency 與 `mul` 相同（2 cycle），所以沿用同一套 stall 與 forwarding。

### 4.3 xqmac8 的指令排列

X1 的 1×1 conv 內層迴圈（反組譯）：

```
ld     a5, 0(a4)         # 8 個 weight
addi   a4, a4, 8
ld     a3, 0(a2)         # 8 個 activation
addi   a2, a2, 8
xqmac8 a3, a3, a5        # Σ a·w
xqmac8 a5, a5, s7        # Σ w（s7 = 0x0101...01）
add    a6, a6, a3
add    a0, a0, a5
bne    a4, s6, loop
```

每條 xqmac8 和用到它結果的 `add` 中間隔一條指令，不觸發 MDU stall；兩條 xqmac8 互相獨立，MDU 是 pipelined 的，連續發出也不會停。編譯器自然排成這樣，不需手動調整。

### 4.4 xqrq 資料路徑：共用 MDU 的乘法器

xqrq 需要一個 32×32 有號乘法。Wally 的 MDU 已經有 64×64 乘法器，xqrq 直接共用，不另外加乘法器：

```
              E 階段                                   M 階段
acc ─ << left ─┐                                    ┌─ >>> 31、溢位飽和
               ├─ mux ─ 64×64 乘法器（部分積）─ [reg] ─ 部分積加總 ─┤─ RoundingDivideByPOT
mult ──────────┘          ↑ +2^30（XqRoundE）          ├─ + offset
rs1 / rs2（mul 用）───────┘                            └─ clamp ─→ XqResultM
descriptor[31:0] ─────────────────── [reg] ───────────────────────┘
```

- **E 階段**：`xqunit` 算出 `x = int32(acc << left)`，和 `sext(multiplier)` 經過 mux 送進原本的乘法器；mul 的 funct3 強制為 000。descriptor 的低 32 bit 存進暫存器帶到 M 階段。
- **捨入常數併進部分積**：gemmlowp 的 SaturatingRoundingDoublingHighMul 要加 nudge（2^30）。`mul.sv` 的第 4 個部分積 `PP4E` 在一般 `mul` 時第 30 bit 一定是 0，xqrq 把它設成 1，乘法器輸出就是 `x·mult + 2^30`，M 階段省掉一個 64 bit 加法器。
- **M 階段**：
  1. `v = (x·mult + 2^30) >>> 31`。gemmlowp 的定義是正數加 2^30、負數加 1 − 2^30，再除以 2^31 往零截斷；兩種情況整理後都等於這一行。唯一會溢位的輸入是 `x = mult = INT32_MIN`，以 `T[63] ^ T[62]` 偵測，結果飽和成 INT32_MAX。
  2. RoundingDivideByPOT 寫成 `(v + 2^(right−1) − (v < 0)) >>> right`（四捨五入、遠離零），`right = 0` 時不變。
  3. 加 offset（int32 環繞），先 clamp min 再 clamp max，sign-extend。

這個算法在寫 RTL 之前，先在 host 上與 Spike 的 `xqrq.h` 比對 2.04 億筆輸入（shift ∈ [−31, 30]），沒有任何不同。

### 4.5 xqrq 的指令排列

X2 中有些 xqrq 下一條就是 `sb` 存回結果（1×1 conv 每個輸出、depthwise 8 條中的 3 條），會停 1 cycle；depthwise 另有 3 條 xqrq 的 descriptor 是前一條 `ld` 載入的（load-use stall）。這些 stall 約佔 kernel cycle 的 1%。

---

## 5. 驗證

| 層級 | 內容 |
|---|---|
| ISA（Spike） | `t_xqmac8`、`t_xqrq` 對 C 參考與 TFLM；整個模型 B0/B1/X1/X2 與 TFLM golden 位元一致 |
| RTL（Wally + VCS） | `t_xqtest`；`t_xqmac8` 10,025 筆；`t_xqrq` 10,039 筆（golden 為 Spike `xqrq.h` 轉錄）；`t_mul` 3,675 筆（確認共用乘法器後標準乘法仍正確，包含 xqrq 後接乘法） |
| Kernel（Wally） | microbenchmark 的 1×1、depthwise、requantize 輸出與 TFLM 參考 kernel 位元一致 |
| 測試有效性 | 故意改壞 RTL（無號乘法、拿掉 2^30、拿掉溢位飽和、改成 round half up、拿掉左移、mul.sv 位寬錯），每一種都被測試抓到 |
| Lint | Verilator `-Wall`：rv64gc、rv64i、rv32gc、rv32i、rv32e 無警告 |

功能驗證在 RTL 層級完成；合成結果用於面積與 Fmax，未做 gate-level 模擬。

---

## 6. 設計取捨

| 選擇 | 決定 | 理由與代價 |
|---|---|---|
| xqmac8 是否累加 | 不累加 | 避免暫存器檔的第三個讀取埠；每 8 MAC 多一條 `add` |
| xqmac8 放在哪 | MDU，2 cycle | 8 個乘法器加加法樹一個 cycle 做不完；放 ALU 會拉低時脈。沿用 MDU 的 stall 機制 |
| xqrq 的乘法器 | 共用 MDU 的 64×64 乘法器 | 不加乘法器。代價是乘法器前多一級運算元 mux；500 MHz 目標下兩版本 Fmax 相同 |
| 2^30 捨入常數 | 併進乘法器的部分積 | 省一個 64 bit 加法器 |
| zero-point | 每個 MAC 加 offset，`Σw` 用 xqmac8 算 | 期中的 zero-point hoisting 依賴特定模型（老師建議移除）；代價是 1×1 的 xqmac8 次數加倍 |
| descriptor | 每層打包一次，每 channel 一個 64 bit | 5 個參數一次帶進來，xqrq 只需兩個來源暫存器；需要 24 KB 靜態記憶體 |

---

## 7. 合成設定

見 `EXPERIMENTS.md` §4。重點：課程 tutorial 的 config 沒有 MDU，改用自訂的 `syn_sram_rv64imc`（保留 M，關掉 atomic、B、K、Zicond、Zcb，cache 與 SRAM 和 tutorial 相同）。
