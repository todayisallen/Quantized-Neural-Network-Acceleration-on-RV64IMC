# RV64IMC 上的量化神經網路推論加速

高等計算機結構期中與期末專題。  
目標：在 **bare-metal RV64IMC** 環境上執行完整的 EfficientNet-Lite0（W8A8 量化，0.385 GMAC），透過 Spike 模擬器量測指令數、分析瓶頸，並設計兩條自訂指令來加速。最終驗證了每一步的輸出都與軟體參考結果達到**位元完全相同（BITEXACT）**。期末再把兩條自訂指令實作進 **CV-Wally** 的 RTL，在 RTL 模擬上量測 cycle 與 CPI，並用 Design Compiler 搭配 SAED32 cell library 合成，評估面積與最高時脈（§10）。

### 專題重點成果一覽

1. **B0 未修改 TFLM 參考實作**：19,575,565,013 條指令（1.000x / 50.82 inst/MAC）
2. **B1 軟體優化（1x1 conv + depthwise）**：3,996,678,368 條指令（4.898x / 10.38 inst/MAC）
3. **X1 + xqmac8（8 路 packed int8 乘加）**：1,709,655,954 條指令（11.450x / 4.44 inst/MAC）
4. **X2 + xqrq（再量化自訂指令）**：1,400,408,431 條指令（13.978x / 3.64 inst/MAC）

全部配置在 x86 與 RV64/Spike 上皆通過 **BITEXACT** 驗證，包含真實圖片測試（LiteRT top-1 輸出為 class 652 military uniform）。

### 期末成果一覽（CV-Wally RTL）

1. **RTL 實作**：`xqmac8` 與 `xqrq` 實作在 CV-Wally（commit `90a467c`）的乘除法單元，`xqrq` 共用原本的 64×64 乘法器；pipeline 的 hazard 邏輯完全沒有修改。
2. **驗證**：在 VCS 上通過 `t_xqmac8`（10,025 筆）、`t_xqrq`（10,039 筆）與確認原本乘法沒被弄壞的 `t_mul`（3,675 筆），結果與 Spike 完全一致。
3. **Kernel cycle 加速（X2 / B1，RTL 模擬，與 §6.5 相同的完整形狀）**：1×1 conv **6.69x** / **5.95x**、depthwise **1.49x** / **1.60x**、requantize **4.41x**，所有輸出與 TFLM 參考 kernel 位元一致。
4. **整個模型 end-to-end（X2 / B1，RTL 模擬）**：42.49 億 → 16.38 億 cycle，加速 **2.59x**（§10.4）。
5. **硬體代價（DC + SAED32）**：邏輯面積 **+1.68%**（含 SRAM 為 +0.16%），Fmax 維持 **487.5 MHz**。

---

## 1. 前置需求與環境準備

先把倉庫抓下來，再執行環境檢查：

```bash
git clone <this-repo> ca-project-repo && cd ca-project-repo/tflm
```

檢查指令：

```bash
bash scripts/setup_env.sh check
```

這個檢查幾秒內就會完成，不會主動安裝任何軟體，只是幫忙確認系統缺哪些工具。

### 環境需求清單

1. **作業系統**：Linux x86_64 或 macOS。
2. **系統基本工具**：`git` / `make` / `g++`（需支援 C++17）/ `python3` / `dtc`（需自行安裝）。
3. **RISC-V Toolchain**：`riscv64-unknown-elf-*` 標準 bare-metal 版本即可（需自行安裝）。
4. **Spike**：`riscv-isa-sim` (commit `f11c7b6`) + `patches/spike-xq.patch`（腳本自動安裝）。
5. **TFLM**：`tflite-micro` (commit `64b3de8`) + `tflm-patch/`（腳本自動安裝）。
6. **Python 套件**：`ai-edge-litert 1.4.0` / `numpy 2.2.6` / `pillow 12.2.0`（腳本自動安裝）。
7. **模型檔**：`model/eff-lite0/model.tflite`（已內建於倉庫中）。

`setup_env.sh` 全程不需要 root 權限，安裝的內容都在使用者指定的路徑下；需自行安裝的第 2、3 項多半需要 root，因此腳本不代為處理。

### 系統套件與 Toolchain 安裝說明

基本工具可透過以下命令安裝：

```bash
# Debian / Ubuntu
sudo apt update && sudo apt install -y git make g++ python3-pip device-tree-compiler autoconf automake libtool

# Fedora / RHEL 9+
sudo dnf install -y git make gcc-c++ python3-pip dtc autoconf automake libtool

# macOS
brew install dtc autoconf automake libtool
```

至於 RISC-V toolchain，**請特別注意一定要用 bare-metal 的 `riscv64-unknown-elf`**：

```bash
# Debian / Ubuntu 直接安裝
sudo apt install -y gcc-riscv64-unknown-elf binutils-riscv64-unknown-elf
```

其他平台可直接下載官方預編譯 Release，解壓後將 `bin/` 目錄加入 PATH 即可：
<https://github.com/riscv-collab/riscv-gnu-toolchain/releases>

> **請不要使用 `riscv64-linux-gnu`。** 那是給 Linux user-space 的三元組，而 `bare/Makefile` 需要的是 `-unknown-elf`。Fedora 主倉庫只提供前者，請改用上面的預編譯 Release。

`bare/Makefile` 的編譯器解析順序如下（第一個命中者即採用，`make -C bare paths` 會印出命中哪一條）：

1. 有指定 `RISCV_MEDANY=` 時，使用 `$(RISCV_MEDANY)/bin/riscv64-unknown-elf-*`。
2. `~/ca-project/riscv-medany` 存在時使用它（本專案開發機）。
3. PATH 上有 `riscv64-unknown-elf-g++` 時使用 PATH。
4. 都沒有則報錯並指回本節。

因此 toolchain 安裝在 `/usr/bin` 即可直接使用，不需要設定任何環境變數。

### 注意事項

1. **不用特地自己編譯 Toolchain**：標準版預設 code model 是 `medlow`，無法連結到 `0x80000000`。我們在倉庫裡附了一份用 `medany` 編譯的 `libgcc`（`tflm/prebuilt/libgcc-medany-rv64imc-lp64.a`），`bare/Makefile` 只要偵測到 `medlow` 就會自動載入它，省下好幾個小時編譯 toolchain 的時間。
2. **特定的 Commit 是重現關鍵**：`MultiplyByQuantizedMultiplier` 的捨入邏輯會隨著 TFLM 版本更新而變動，而我們的自訂指令 `xqrq` 必須與它保持 bit-level 對齊，因此我們鎖定了此 commit。
3. **更換編譯器時記得清空快取**：如果更換了 Toolchain 或 `libgcc`，請務必先執行 `rm -rf bare/build`。`make` 只比對檔案時間戳記，沿用舊的物件檔連結出來的結果不會對應當前的建置設定，而且不會有任何警告。

---

## 2. 快速開始流程

要重現我們的實驗結果，可以直接執行環境建置腳本：

```bash
cd ca-project-repo/tflm          # 若尚未切進去
bash scripts/setup_env.sh all
```

執行 `setup_env.sh all` 時，系統會依序完成以下 5 個步驟（每步執行完後都會進行自我驗證）：

1. **`python`（約 2 分鐘）**：安裝 `ai-edge-litert`、`numpy` 與 `pillow`。
2. **`spike`（約 15 分鐘）**：複製 `riscv-isa-sim`、套用本專案特製 patch、編譯並完成安裝。
3. **`tflm`（約 10 分鐘）**：複製 `tflite-micro`、套用 `tflm-patch/`，建置 x86 與 riscv64 兩個函式庫。
4. **`gen`（約 5 分鐘）**：產生模型的 C 語言陣列、固定輸入資料與校正 golden 值。
5. **`verify`（約 5 分鐘）**：執行 kernel 等價性測試、自訂指令測試以及完整模型的 BITEXACT 驗證。

全部流程大約需要 **35 分鐘**。如果你只想重跑特定階段，可以使用單獨指令：

```bash
bash scripts/setup_env.sh spike      # 只重建 Spike
bash scripts/setup_env.sh verify     # 只重跑驗證
```

環境準備好後即可進行量測。所有結果都會寫進 `results/`，本檔的數字全部出自那裡。

### 量測腳本

**指令數對照（`measure.sh`）**

```bash
bash scripts/measure.sh B0 B1 B1C B1D X1 X2   # 六種配置，約 5 分鐘
bash scripts/measure.sh X2                    # 只量單一配置
bash scripts/measure.sh --summary-only         # 不重跑，只從既有結果重產對照表
```

產出 `results/<CONFIG>.txt`（完整輸出，含每個 operator 的指令數）、
`results/<CONFIG>.size.txt`（section 大小）與 `results/summary.md`（§6.1 的對照表）。

**指令組成（`instr_mix.sh`）**

```bash
bash scripts/instr_mix.sh X2
```

產出 `results/<CONFIG>.mix.txt`，內容是指令分類、使用頻率前 15 名、各函式的指令組成。

這個腳本靠 Spike 的 `-g` PC histogram，所以 Spike 必須是用 `--enable-commitlog`
編的；另外需要 `tests/env/build/t01_plain`，第一次請先跑 `bash tests/env/run.sh`（應得 21/21）。
執行時間與指令數成正比，實測：X1 約 30 秒、B1 約 1 分鐘、**B0 約 6 分鐘**。

**真實圖片驗證（`verify_image.sh`）**

```bash
bash scripts/verify_image.sh B0 B1 X1 X2      # 約 5 分鐘
```

產出 `results/image_check.txt`：LiteRT 的 top-1、跨框架比對，以及各配置在 x86 與
RV64 上的 BITEXACT 結果與真實圖片下的指令數。

**Kernel microbenchmark**

```bash
for C in B1 X1 X2; do make -C bare CONFIG=$C bench_run; done
```

只輸出到畫面，不寫檔。比較 TFLM 參考 kernel 與本專案 kernel 在同一個執行檔內的指令數。

**單獨跑一個配置**

```bash
make -C bare CONFIG=X2 run        # 完整模型，印出 Invoke 與每層指令數
make -C bare paths                # 印出實際使用的編譯器、Spike、TFLM 路徑
```

### 配置代號

| CONFIG | 內容 |
|:--|:--|
| `B0` | 未修改的 TFLM 參考實作 |
| `B1C` | 只開 1×1 conv 的優化 |
| `B1D` | 只開 depthwise 的優化 |
| `B1` | 兩項軟體優化都開 |
| `X1` | B1 + `xqmac8` |
| `X2` | X1 + `xqrq` |

---

## 3. 常見問題：沒套用 Spike Patch 的狀況

`xqmac8` 與 `xqrq` 是我們自訂的新指令，標準版的 Spike 並不認識它們。

如果使用沒有套用 patch 的 Spike 執行 X1/X2，Spike 遇到未知指令時會觸發 illegal instruction trap。由於 bare-metal 沒有掛載 trap handler，預設會跳回 `0x0`，進而引發無窮 trap 迴圈。

* **典型症狀**：畫面上印出前幾行文字後就完全卡住、沒有任何錯誤訊息，一直跑到 timeout。
* **確認方式**：

```bash
# 確認使用的是哪一支 Spike
which spike

# 確認 patch 有套上 —— 這兩個檔案只會被 patch 修改
grep -c MATCH_XQRQ <riscv-isa-sim>/riscv/encoding.h
grep -c xqrq       <riscv-isa-sim>/riscv/riscv.mk.in

# 最直接的方式：執行自訂指令測試
make -C bare t_xqrq_run
```

> `spike --help` 列出的是命令列選項，不會列出支援的指令，因此無法用它判斷 patch 是否套上。

---

## 4. 分階段手動建置細節

如果你想逐步了解專案建置過程，可以按照以下 4 個步驟進行：

### 步驟 1：建立並 Patch Spike

```bash
git clone https://github.com/riscv-software-src/riscv-isa-sim.git
cd riscv-isa-sim && git checkout f11c7b6
git apply <repo>/tflm/patches/spike-xq.patch
mkdir -p build && cd build
../configure --prefix=$HOME/ca-project/riscv --enable-commitlog --without-boost-asio
make -j8 && make install
```

> **注意**：`--enable-commitlog` 絕對不能省，因為我們的 `scripts/instr_mix.sh` 需要利用 Spike 的 `-g` PC histogram 功能來進行指令組成分析。

`spike-xq.patch` 的改動主要分為三個部分：

1. **新增指令實作檔**：加入 `riscv/insns/xqtest.h`、`xqmac8.h` 與 `xqrq.h`，作為三條自訂指令的核心行為邏輯。
2. **補充編碼定義**：修改 `riscv/encoding.h`，定義 `MATCH_XQMAC8` 與 `MATCH_XQRQ` 等指令 Opcode 及 Mask 匹配規則。
3. **註冊至 Spike 解碼器**：修改 `riscv/riscv.mk.in`，將新指令納入編譯清單，確保 Spike 能正確解碼並執行。

另外，`tflm/patches/spike/insns/` 存放了這三個 `.h` 的獨立副本，程式碼與 Patch 新增的內容完全一致。這樣設計主要有兩個好處：

* **方便閱讀與審查**：即便不套用 Patch，也能直接查閱自訂指令的實作細節（對應交件第 3 項）。
* **容錯後備機制**：當 `git apply` 因環境差異失敗時，可以作為備用檔案直接手動複製覆蓋；`setup_env.sh` 在 `spike` 建置階段即採用此備援邏輯。

### 步驟 2：建立並 Patch TFLM

```bash
git clone https://github.com/tensorflow/tflite-micro.git
cd tflite-micro && git checkout 64b3de8
MK=tensorflow/lite/micro/tools/make/Makefile
make -f $MK third_party_downloads

# 套用專案特製的 tflm-patch
mkdir -p tensorflow/lite/micro/riscv64_generic
cp <repo>/tflm/tflm-patch/debug_log.cc tensorflow/lite/micro/riscv64_generic/
cp <repo>/tflm/tflm-patch/riscv64_generic_makefile.inc tensorflow/lite/micro/tools/make/targets/

make -f $MK TARGET=linux TARGET_ARCH=x86_64 microlite -j8
make -f $MK TARGET=riscv64_generic TARGET_ARCH=riscv64 microlite -j8

export TFLM_ROOT=$PWD
```

我們在這裡處理了兩個關鍵問題：

1. **`debug_log.cc`**：原版程式依賴 `vfprintf(stderr, ...)`，這在 bare-metal 上會拉入龐大的 C 函式庫。我們將其替換為輕量化的 vsnprintf 格式化後直接輸出至 HTIF。
2. **`riscv64_generic_makefile.inc`**：修正 TFLM 預設只有 RV32 設定的問題，將目標調整為 `rv64imc_zicsr` / `lp64` / `medany`。

> **小提醒**：`TARGET_ARCH=riscv64` 必須從命令列傳入。Makefile 內部在載入標的設定檔之前就已經決定了輸出目錄路徑，不傳會生成到錯誤的資料夾名稱（`..._x86_64_...` 而非 `..._riscv64_...`）。

### 步驟 3：產生模型資料庫 (gen/ 目錄)

```bash
cd <repo>/tflm
MODEL=../model/eff-lite0/model.tflite

python3 tools/model_info.py  $MODEL --out gen
python3 tools/gen_model_c.py $MODEL --out gen
python3 tools/gen_io.py      $MODEL --out gen --seed 0

make -C host CONFIG=B0 run
python3 tools/gen_golden_from_bin.py host/tflm_out.bin --out gen --config B0
find gen -type f -exec touch {} +
```

後續的腳本會把 golden 資料從 LiteRT 轉為 TFLM@x86 的輸出。請記得執行 `touch`，讓生成檔案的時間戳記更新，避免 `make` 判斷檔案沒變而跳過編譯。

### 步驟 4：執行驗證測試

```bash
make -C bare paths
make -C host paths

bash tests/kernel/run.sh
make -C bare t_xqrq_run
make -C bare CONFIG=X2 run
```

---

## 5. 模型架構與算子統計

我們使用的是 `model/eff-lite0/model.tflite` (W8A8 全整數量化模型)，其基本參數如下：

1. **輸入規格**：`images` [1, 224, 224, 3] `uint8`（scale 0.012566016986966133，zero_point 131）
2. **輸出規格**：`Softmax` [1, 1000] `uint8`（scale 0.00390625，zero_point 0）
3. **運算量**：385,187,552 MACs（共 64 個 op，8 種 operator 種類）
4. **浮點張量數**：0（推論全程皆為整數運算）
5. **量化型別**：所有 weight 與 activation 皆為 `int8`，bias 與 per-channel 量化參數為 `int32`；僅輸入輸出兩個張量是 `uint8`，由 op 0 與 op 63 的 `QUANTIZE` 橋接。

前四點可以藉由執行 `python3 tools/model_info.py model/eff-lite0/model.tflite` 直接從模型讀出；第 5 點是逐一列出全部張量的 dtype 得到的結果（全部張量中只有上述兩個 I/O 不是 `int8` 或 `int32`）。

### 模型架構

| 階段 | op idx | 輸出 shape | 說明 |
|:--|:--|:--|:--|
| 輸入再量化 | 0 | 224×224×3 | uint8 → int8 |
| **stem 3×3 conv** | 1 | 112×112×32 | stride 2，**`CONV_2D` 裡唯一的非 1×1** |
| MBConv ×1 | 2–3 | 112×112×16 | DW 3×3，無展開，只有 DW → 投影 |
| MBConv ×2 | 4–10 | 56×56×24 | DW 3×3，stride 2，1 個殘差 |
| MBConv ×2 | 11–17 | 28×28×40 | **DW 5×5**，stride 2，1 個殘差 |
| MBConv ×3 | 18–28 | 14×14×80 | DW 3×3，stride 2，2 個殘差 |
| MBConv ×3 | 29–39 | 14×14×112 | **DW 5×5**，2 個殘差 |
| MBConv ×4 | 40–54 | 7×7×192 | **DW 5×5**，stride 2，3 個殘差 |
| MBConv ×1 | 55–57 | 7×7×320 | DW 3×3 |
| head 1×1 conv | 58 | 7×7×1280 | |
| global average pool | 59 | 1×1×1280 | |
| reshape | 60 | 1280 | |
| fully connected | 61 | 1000 | |
| softmax | 62 | 1000 | |
| 輸出再量化 | 63 | 1000 | int8 → uint8 |

每個 MBConv 區塊的結構是「1×1 展開 → depthwise → 1×1 投影」，當輸入輸出形狀相同時會多一個 `ADD` 殘差。depthwise 的 kernel 尺寸依 stage 而異：16 層裡有 7 層 3×3、9 層 5×5，順序為 3,3,5,3,5,5,3（與 EfficientNet-B0 相同）。解析度總共下降五次：224 → 112 → 56 → 28 → 14 → 7（發生在 op 1、5、12、19、41）；通道走向為 32 → 16 → 24 → 40 → 80 → 112 → 192 → 320 → 1280。

### Operator 種類統計與優化策略

我們針對模型中的算子進行了統計分析：

1. **`CONV_2D` (共 33 次)**：我們發現這 33 個卷積中，有 32 個都是 **1x1 conv**（16 個區塊的展開與投影，扣掉第一個區塊沒有展開，再加上 head 的 1x1）。因此我們特別撰寫了 `conv_xq` 來全面加速 1x1 卷積；唯一一個非 1x1 卷積是第一層的 3x3 stem conv，這部分我們不進行優化。
2. **`DEPTHWISE_CONV_2D` (共 16 次)**：全部導向我們優化的 `dwconv_xq` 核心處理。
3. **`ADD` (9 次)** 與 **其他運算子 (6 次)**：包含兩端的 `QUANTIZE`、pool、reshape、FC 與 softmax，這些算子佔總執行時間低於 3%，因此維持原樣不另外修改。

---

## 6. 實驗結果與性能數據

### 6.1 各配置執行指令數對照

測試條件為固定隨機種子 0，量測單位為已退休指令數 (`instret`)：

| 配置 | Invoke 指令數 | 相對 B0 加速比 | inst/MAC | AllocateTensors | 框架 Overhead | `.text` 區段大小 | 結果判定 |
|:--|---:|---:|---:|---:|---:|---:|:--|
| **B0** | 19,575,565,013 | 1.000x | 50.82 | 15,057,926 | 4,473 | 121,782 | BITEXACT |
| **B1C** | 5,579,181,844 | 3.509x | 14.48 | 15,057,926 | 4,473 | 117,386 | BITEXACT |
| **B1D** | 17,993,061,537 | 1.088x | 46.71 | 15,057,926 | 4,473 | 121,308 | BITEXACT |
| **B1** | 3,996,678,368 | 4.898x | 10.38 | 15,057,926 | 4,473 | 116,912 | BITEXACT |
| **X1** | 1,709,655,954 | 11.450x | 4.44 | 15,057,926 | 4,473 | 117,078 | BITEXACT |
| **X2** | 1,400,408,431 | 13.978x | 3.64 | 15,057,926 | 4,473 | 116,466 | BITEXACT |

#### 數據分析：

1. **獨立優化可加性**：B1C（僅開 1x1）與 B1D（僅開 depthwise）節省的指令數分別為 `13,996,383,169` 與 `1,582,503,476`。兩者相加精準等於 B1 節省的總指令數，證明兩項優化處理的運算完全沒有重疊。
2. **無浮點運算**：`Invoke` 執行期間浮點指令數為 0。浮點運算僅出現在 `AllocateTensors` 階段（`__muldf3` 4,385,796 條 + `__divdf3` 2,118,476 條，佔該階段 43%），用於初始化時計算乘數，後續推論的時候都是整數運算。
3. **程式碼體積縮減**：X2 配置的 `.text` 區段比 B0 還小了 5,316 bytes（5.3 KB，−4.4%）。因為自訂指令 `xqrq` 把原本需要多道指令組合的 clamp 與 offset 運算塌縮成單一指令，不僅變快，程式碼也變輕量了。
4. **健全性檢查**：`AllocateTensors` 與框架 Overhead 在六種配置中完全相同 —— B1/X1/X2 都沒有改動 Prepare 階段，本來就應該一致。

### 6.2 X2 配置的指令組成分析

在最終的 X2 配置中，指令分布如下：

1. **Load 指令**：278,016,591 (19.28%)
2. **Store 指令**：26,586,780 (1.84%)
3. **Mul/Div 指令**：76,454,267 (5.30%)
4. **ALU 指令**：614,633,647 (42.62%)
5. **Branch 分支指令**：350,438,561 (24.30%)
6. **Jump 跳躍指令**：4,870,470 (0.34%)
7. **Custom 自訂指令**：90,970,656 (6.31%)

總計 1,441,995,133 條（上列七類之外另有 CSR 264 條與未分類 23,897 條，主要是 `zext.b`），其中壓縮指令 (RVC) 557,756,102 條（38.68%）。此處的 histogram 涵蓋整個程式（含 `AllocateTensors` 與啟動碼），因此總數略高於 `Invoke`。

衍生指標（同樣出自 `results/<CONFIG>.mix.txt`）：

| 指標 | B0 | B1 | X1 | X2 |
|:--|---:|---:|---:|---:|
| MAC / instruction | 0.0196 | 0.0954 | 0.2200 | **0.2671** |
| instruction / MAC | 50.93 | 10.48 | 4.55 | **3.74** |
| load+store / MAC | 10.98 | 2.39 | 0.86 | **0.79** |
| RVC 比例 | 26.40% | 37.60% | 44.08% | 38.68% |

`load+store / MAC` 從 10.98 降到 0.79（13.9 倍）是記憶體指令開銷的直接指標：
B0 每個 MAC 要將近 11 次記憶體存取，因為 `Offset()` 每個 MAC 都重算兩次位址、
每次重新載入；改成指標行走後降到 2.39，兩條自訂指令再把它壓到 0.79。

RVC 比例在 X2 反而下降，是因為自訂指令以 `.insn` 編碼、固定 32-bit 不可壓縮，
而它取代掉的是一串可壓縮的指令。

> **自訂指令驗證**：X2 觸發的自訂指令中，`xqmac8` 占 84,634,368 次，`xqrq` 占 6,336,288 次。`xqmac8` 剛好是 1×1 全部 MAC 數 338,537,472 的 2/8：每 8 個 MAC 用兩條，一條算 Σw·a、一條現算 Σw（見 §9.2）。`xqrq` 的部分，我們比對了模型結構理論計算出的輸出元素數量（6,737,696 個），扣除掉走參考實作的 stem 層（401,408 個）後，理論值剛好也是 `6,336,288` 次，落差為 **0**。

### 6.3 各主要 operator 的執行貢獻

X2 配置下，把 64 個 op 依類型加總（資料出自 `results/X2.txt` 的 per-operator 表）：

| operator | 次數 | 指令數 | 占 `Invoke` |
|:--|--:|---:|---:|
| `CONV_2D` | 33 | 1,011,798,288 | 72.3% |
| `DEPTHWISE_CONV_2D` | 16 | 349,451,877 | 25.0% |
| `ADD` | 9 | 25,117,928 | 1.8% |
| `FULLY_CONNECTED` | 1 | 11,581,083 | 0.8% |
| `AVERAGE_POOL_2D` | 1 | 1,160,393 | 0.1% |
| `QUANTIZE` | 2 | 909,599 | 0.1% |
| `SOFTMAX` | 1 | 383,749 | 0.0% |
| `RESHAPE` | 1 | 1,041 | 0.0% |
| 合計 | 64 | 1,400,403,958 | 100.0% |

逐層加總與 `Invoke` 1,400,408,431 相差 **4,473 條**，正好等於 §6.1 的框架 overhead。

如果把 `CONV_2D` 拆開來看，會發現一個非常不直覺的對比：

| 算子類別 | 執行指令數 | 占 `Invoke` 比例 | 運算量 (MAC) 占比 |
|:--|---:|---:|---:|
| **op 1 的 3×3 stem**（走參考實作） | 521,054,588 | **37.2%** | 2.81% |
| **其餘 32 個 1×1 conv**（走 `conv_xq` + 自訂指令） | 490,743,700 | 35.0% | **87.9%** |

**單獨一個完全沒優化的 3×3 卷積，產生的指令數竟然比全部 32 個優化過的 1×1 卷積加起來還要多。**

這個數據呈現出極度強烈的對比：
* **3×3 stem** 雖然只占了全模型 2.81% 的 MAC，卻因為走 TFLM 的預設軟體參考實作（包含了大量未內聯的通道尋址、邊界檢查與純量迴圈），吃掉了 37.2% 的總指令數。
* **32 個 1×1 卷積** 承載了接近九成的總運算量（338,537,472 MAC，87.9%），但在打包記憶體存取以及 `xqmac8` / `xqrq` 自訂指令的雙重加速下，總指令數只占 35.0%。

這也直接點出了我們目前架構的下一個最大瓶頸——這並非 ISA 或硬體的極限，純粹是軟體層面的問題。第一層 stem 在結構上同樣能套用打包矩陣乘法與自訂指令加速，是後續最佳化最顯著的潛力點。

### 6.4 三大瓶頸

依量測結果排序：

1. **記憶體指令開銷** —— B0 的 `load+store / MAC` 是 10.98，因為 TFLM 參考實作的
   `Offset()` 每個 MAC 要重算兩次位址、每次重新載入。改成指標行走後降到 2.39，
   兩條自訂指令再壓到 **0.79**（13.9 倍）。**已解決。**
2. **再量化開銷** —— 每個輸出元素都要「定點乘 → 捨入 → 位移 → 加 zero-point →
   飽和」。X2 用 `xqrq` 把這一串收成一條指令，省下 309,247,523 條（X1 → X2）。
   **已解決。**
3. **未特化的 3×3 卷積** —— 上表的 37.2%。`conv_xq` 只特化 1×1，其餘一律退回參考
   實作。這是軟體問題不是 ISA 問題：因為結構上它也可以改寫成用 `xqmac8`。而這也是之後可以優化的部分

另外 B0 的分支指令占 38.07%（7,468,861,913 條），比 ALU 的 26.58% 還多 —— 一個
MAC 密集的 workload 裡分支比算術多，來自參考 kernel 的迴圈與邊界檢查。B1 把它
降到 681,216,386 條（11.0 倍）。

### 6.5 Microbenchmark 與真實圖片測試

在單獨 Kernel 效能測試上（比較參考 kernel 與本專案優化 kernel，以下為 X2 配置）：

1. **1x1 Conv (K=192)**：從 10.414 inst/MAC 降至 **1.221 inst/MAC** (8.52x 加速)
2. **1x1 Conv (K=48)**：從 11.659 inst/MAC 降至 **1.508 inst/MAC** (7.72x 加速)
3. **Depthwise (14x14x240)**：從 28.901 inst/MAC 降至 **11.528 inst/MAC** (2.50x 加速)
4. **Depthwise (28x28x96)**：從 29.250 inst/MAC 降至 **9.686 inst/MAC** (3.01x 加速)
5. **Requantize**：每個輸出元素從 53.312 條降至 **11.000 條** (4.84x 加速)

三個配置的本專案 kernel（inst/MAC）：

| Kernel | TFLM 參考 | B1 | X1 | X2 |
|:--|---:|---:|---:|---:|
| 1x1 Conv (K=192) | 10.414 | 8.351 | 1.461 | 1.221 |
| 1x1 Conv (K=48) | 11.659 | 9.409 | 2.474 | 1.508 |
| Depthwise (14x14x240) | 28.901 | 16.882 | 16.882 | 11.528 |
| Depthwise (28x28x96) | 29.250 | 15.197 | 15.197 | 9.686 |

TFLM 參考那一欄取 X2 那次的執行（三次之間只因編譯器 inline 決策差 0.1% 以內）。depthwise 在 B1 與 X1 完全相同，因為 `xqmac8` 只用在 1x1；X1 → X2 兩種 kernel 都再下降，因為 `xqrq` 兩邊都有用。所有 case 的輸出都與參考實作位元一致。

> **此處的「參考」與 B0 不是同一個基線。** B0 的參考 kernel 來自 `libtensorflow-microlite.a`（使用 TFLM 自己的建置旗標）；microbenchmark 裡則是把同一份參考演算法實例化在我們的 translation unit、以 `-O2` 完全內聯，因此快了 2.4–4.8 倍。兩個數字各有意義：**13.978x** 是相對於未修改的 TFLM（規格書定義的 B0），**8.52x** 則是相對於同樣編譯情境下的同一份參考演算法。

#### 真實圖片數據：

使用軍服照片測試時，各配置的 `Invoke` 與固定種子輸入的差異如下：

| 配置 | 真實圖片 | 種子 0 | 差異(指令數) |
|:--|---:|---:|---:|
| B0 | 19,575,470,856 | 19,575,565,013 | 94,157 |
| B1 | 3,996,584,211 | 3,996,678,368 | 94,157 |
| X1 | 1,709,561,797 | 1,709,655,954 | 94,157 |
| **X2** | 1,400,397,088 | 1,400,408,431 | **11,343** |

實測發現指令數會隨輸入改變，主因是傳統 clamp 帶有條件分支：數值超出範圍被夾住時才會多跑指令，被夾幾次完全看資料。前三個配置的變動量完全一樣，是因為輸出 bit 完全對齊、夾住的次數相同，這剛好能拿來當 sanity check。

X2 直接把 clamp 併入 xqrq 指令內部，不管輸入什麼資料都是單一指令完成。我們逐層核對 64 個 operator，發現 32 個 1×1 conv 與 16 個 depthwise 在兩種輸入下的指令數完全相同（差距為 0）。全模型唯一還有變動的卷積，只有走參考實作的 op 1（3×3 stem，少了 34,700 條）；其餘微幅變動則來自 9 個 ADD（合計 +23,000）、pool（+513）、FC（+8）與 softmax（−164）。正負相抵後淨差 11,343 條，成功消除了 88% 的輸入資料波動。換句話說，只要經過自訂指令優化的卷積層，執行指令數已經做到完全決定性（deterministic），不再受輸入資料影響。

---

## 7. 比較基準與捨入模式說明

在進行驗證時，我們定義了兩種不同嚴格度的比較：

1. **TFLM vs LiteRT（跨框架）**：允許極少數結果有 1 LSB 的微小落差（實測 1000 個輸出中有 6 個，不一致率 0.6%），這是由於不同框架底層浮點轉整數的實作細節不同所致。
2. **RV64/Spike vs x86（同一套 C++）**：**BITEXACT**。相同的 C++ 原始碼在不同的 ISA 上執行，結果必須完全一致。

另外，TFLM 內部支援「單次捨入」與「雙次捨入」兩種模式。我們採用的 TFLM預設使用 **gemmlowp 雙次捨入**，因此我們在 `spike-xq.patch` 中的 `xqrq` 邏輯也是完全對齊雙次捨入的行為。若未來要更換 TFLM 版本，需要特別留意這一點。

### 驗證測試預期結果

驗證分成三個層級：**單一指令**（`t_xqmac8` / `t_xqrq`）、**kernel**（`tests/kernel/run.sh`、`bench_run`）、**完整模型**（`CONFIG=X2 run`、`verify_image.sh`）。

| 測試 | 測什麼 | 預期輸出 |
|:--|:--|:--|
| `t_xqmac8` | **`xqmac8` 的指令語意**：8 個 lane 各自的 sign-extend、不累加（`rd` 的舊值必須被忽略）、以及 ±127 / −128 這類邊界值。directed 案例加上大量隨機案例，golden 由 C 直接算出。 | `pass=10025  fail=0` |
| `t_xqrq` | **`xqrq` 的指令語意**：捨入模式是否與 TFLM 一致、gemmlowp 內部朝零截斷的除法、offset 在 int32 相加時的環繞、descriptor 的打包與解包、int32 飽和、clamp 上下界。golden 直接呼叫 TFLM 本體的 `MultiplyByQuantizedMultiplier`。 | `pass=10037  fail=0`（37 directed + 10,000 randomized） |
| `tests/kernel/run.sh` | **kernel 等價性**：`conv_xq` 與 `dwconv_xq` 兩個改寫過的 kernel，輸出是否與 TFLM 參考實作位元相同。跑在 x86、秒級，不需要 Spike，是改 kernel 之後最快的回歸測試。 | 全部與參考實作位元相同 |
| `make bench_run` | **microbenchmark 的正確性**：量指令數之外，每個 case 也把兩邊的輸出逐 byte 比對，所以它同時是效能量測與正確性檢查。 | 離開碼 0（所有 case 位元相同） |
| `make -C bare CONFIG=X2 run` | **完整模型**：整個 EfficientNet-Lite0 在 RV64/Spike 上跑完，1000 個輸出與 x86 的 golden 比對。 | `BITEXACT  1000 個輸出全部位元一致` |
| `bash scripts/verify_image.sh B0 B1 X1 X2` | **真實圖片的絕對正確性**：LiteRT 的 top-1 是否符合該圖的已知標籤（不依賴另一個實作的唯一檢查）、跨框架差異、四個配置在 x86 與 RV64 兩個 ISA 上的一致性。 | `結果: 通過` |

前兩項對應規格 §3 的「Verify results against a software reference」與 §5 的
「Xqmac passes directed and randomized verification tests」。

這兩個指令測試可以透過 `bash scripts/setup_env.sh verify` 一併完成，若想針對單一指令除錯，也可以獨立執行：

```bash
cd <repo>/tflm

# 1. 執行 t_xqrq 測試
make -C bare t_xqrq_run

# 2. 執行 t_xqmac8 測試（未包進 Makefile，需直接編譯並交給 Spike 執行）
riscv64-unknown-elf-gcc -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany \
  -O2 -nostdlib -nostartfiles \
  -ffreestanding -fno-builtin -fno-tree-loop-distribute-patterns \
  -T ../tests/env/link.ld \
  bare/t_xqmac8.c -o /tmp/t_xqmac8
spike --isa=rv64imc_zicsr -m64 /tmp/t_xqmac8 </dev/null | tail -3
```

`-fno-tree-loop-distribute-patterns` 不能省：`t_xqmac8.c` 裡有一個填值迴圈，GCC 會把它認成 memset 的 pattern 而產生對 `memset` 的呼叫，但 `-nostdlib` 沒有 libc，連結時就會 `undefined reference to 'memset'`。

---

## 8. 專案目錄結構與交件對照

### 交件項目對照表

1. **Source Code (bare-metal)**：`tflm/app/`、`tflm/bare/`、`tflm/host/`
2. **Model & Conversion Tools**：`model/eff-lite0/model.tflite`、`tflm/tools/*.py`
3. **Spike / Custom ISA 實作**：`tflm/patches/spike-xq.patch`、`tflm/patches/spike/insns/`（指令編碼與語意見 §9）
4. **CV-Wally RTL 改動**：`wally/cvw-xq.patch`（自訂指令）、`wally/cvw-synth.patch`（合成設定），實作說明見 §10.2
5. **Verification Tests**：Spike 上的 `tflm/bare/t_xqmac8.c`、`tflm/bare/t_xqrq.cc`；Wally 上的 `tflm/wally/t_xqtest.c`、`tflm/wally/t_xqrq.c`、`tflm/wally/t_mul.c` 與加 `-DPLAT_WALLY` 的 `t_xqmac8.c`
6. **Benchmark Scripts**：`tflm/scripts/*.sh`、`make -C bare bench_run`（Spike）、`make -C bare bench_wally_run`（Wally kernel）、`tools/e2e/`（Wally 整個模型）
7. **Performance Measurements**：`tflm/results/`、`results/`；RTL cycle 與合成結果見 §10.4、§10.5
8. **Design-space Analysis**：`DESIGN.md` 與報告
9. **期末報告**：`Final Project.pdf`
10. **README 與預期效能數據**：`README.md`

### 目錄結構

```
model/             模型檔案與 Phase-0 驗證腳本
tests/env/         Spike 環境自檢（tflm/bare/link.ld 衍生自此）
wally/             CV-Wally 的改動（cvw-xq.patch、cvw-synth.patch）
tools/e2e/         把整個模型切段、平行跑 RTL 模擬並加總 cycle 的工具
results/           期末的 RTL 與合成結果（rtl_results.md、e2e/）
tflm/
├── app/           與平台無關的核心演算法 (conv_xq.cc, dwconv_xq.cc, xqrq.h)
├── bare/          RV64 Bare-metal 平台層與測試 Makefile（含 Wally 版 bench）
├── wally/         CV-Wally RTL 上的指令測試 (t_xqtest.c, t_xqrq.c, t_mul.c)
├── host/          x86 平台層（用於快速開發驗證）
├── tools/         模型分析、C 陣列生成與指令分析工具
├── scripts/       自動化建置與測試腳本 (setup_env.sh, measure.sh 等)
├── tests/kernel/  x86 Kernel 等價性測試
├── patches/       Spike 自訂指令 Patch 檔與 insn 原始碼
├── prebuilt/      medany 編譯的 libgcc.a（省去自建 toolchain）
├── tflm-patch/    對 TFLM 的兩項修改（debug_log + riscv64 target）
├── results/       詳細測試數據與紀錄檔（本檔所有數字的來源）
└── gen/           由工具產生，不納入版本控制
```

---

## 9. 自訂指令規格（編碼與語意）

### 9.1 編碼

三條指令都放在 **custom-0**（opcode `0x0b` = `0001011`），使用標準 R-type 欄位：

```
 31      25 24   20 19   15 14  12 11   7 6        0
┌──────────┬───────┬───────┬──────┬──────┬──────────┐
│  funct7  │  rs2  │  rs1  │funct3│  rd  │  opcode  │
│    0     │       │       │      │      │   0x0b   │
└──────────┴───────┴───────┴──────┴──────┴──────────┘
```

| 指令 | funct3 | MATCH | MASK |
|:--|--:|:--|:--|
| `xqtest` | 0 | `0x0000000b` | `0xfe00707f` |
| `xqmac8` | 1 | `0x0000100b` | `0xfe00707f` |
| `xqrq` | 2 | `0x0000200b` | `0xfe00707f` |

MASK `0xfe00707f` 蓋住 funct7(31:25)、funct3(14:12) 與 opcode(6:0)，因此 funct7
固定為 0，同一個 opcode 下還有 127 個 funct7 編碼空間可用。`xqtest` 是建置初期
用來確認解碼器接線正確的 smoke test，不參與推論。

kernel 端用 `.insn` 指令組合發出，不需要修改 binutils：

```c
__asm__(".insn r 0x0b, 1, 0, %0, %1, %2" : "=r"(sum) : "r"(a), "r"(w));  // xqmac8
__asm__(".insn r 0x0b, 2, 0, %0, %1, %2" : "=r"(out) : "r"(acc), "r"(desc)); // xqrq
```

### 9.2 `xqmac8 rd, rs1, rs2`

8 路 packed int8 乘加，**不累加**：

```
rd = Σ(i=0..7) sext8(rs1[8i+7:8i]) × sext8(rs2[8i+7:8i])
```

- **`rs1`**：8 個 int8，packed 在 64 bit 裡
- **`rs2`**：8 個 int8，同樣的 packing
- **`rd`**：8 個乘積的和，sign-extend 到 XLEN。**write-only** —— 不讀 `rd` 的舊值

不累加的理由：如果寫成 `rd += …`，指令要讀 `rs1`、`rs2`、`rd` 三個暫存器，
但整數暫存器檔只有兩個讀取埠。改成只讀 `rs1`、`rs2`，硬體上跟一般 R-type
指令一樣，累加交給下一條一般的 `add`。結果的範圍是 [−130,048, +131,072]，
不會溢位。

kernel 不做 zero-point 外提，每個輸出元素都完整算出 Σ w·(a + z)。但 a + z 的
範圍是 [−256, 255]，放不進 int8，不能直接餵給 `xqmac8`，所以拆成
Σ w·a + z·Σw，兩項都在算這個輸出時現算：

```c
acc   += xqmac8(a8, w8);                     // Σ w·a
sum_w += xqmac8(w8, 0x0101010101010101);     // Σ w（權重各乘 1 再加總）
...
acc += z * sum_w;
```

所以每 8 個 MAC 用兩條 `xqmac8`。Σw 不預先算、不跨像素共用。

### 9.3 `xqrq rd, rs1, rs2`

把再量化的五個步驟收成一條指令。

- **`rs1`**：int32 累加器（取低 32 bit）
- **`rs2`**：64 bit descriptor，欄位配置如下
- **`rd`**：int8 結果，sign-extend 到 XLEN。**write-only** —— 與 `xqmac8` 相同，
  兩條指令都只讀 `rs1`、`rs2`

| 位元 | 欄位 | 寬度 | 型別 |
|:--|:--|--:|:--|
| 63:32 | `multiplier` | 32 | int32 |
| 31:24 | `shift` | 8 | int8（有號，可為負） |
| 23:16 | `offset` | 8 | int8（輸出 zero-point） |
| 15:8 | `min` | 8 | int8（飽和下界） |
| 7:0 | `max` | 8 | int8（飽和上界） |

運算順序：

```
1. 定點乘：SaturatingRoundingDoublingHighMul(acc, multiplier)
2. 捨入右移（shift 為負）或左移（shift 為正）
3. += offset          ← 在 int32 裡，溢位時環繞
4. clamp 到 [min, max]
5. sign-extend 到 XLEN 寫入 rd
```

---

## 10. 期末：在 CV-Wally 上實作自訂指令

期中的所有數字都來自 Spike，Spike 只告訴我們「執行了幾條指令」，不會告訴我們「花了幾個 cycle」，也不知道硬體要付出多少面積。期末我們把 `xqmac8` 與 `xqrq` 真正做進 CV-Wally 的 RTL，在 RTL 模擬上量 cycle 與 CPI，再用 Design Compiler 搭配 SAED32 cell library 合成，量出面積與最高時脈，最後算出 speedup/area。

整個期末的流程如下：

1. **架環境**：在學校工作站上把 CV-Wally 與 VCS 跑起來，讓 Wally 能執行我們自己的 bare-metal 程式。
2. **量 baseline**：在未修改的 Wally 上量 B1 kernel 的 cycle 與 CPI。
3. **實作 RTL**：先用一條最簡單的 `xqtest` 確認 decoder 到乘除法單元（MDU）的接線，再依序做 `xqmac8` 與 `xqrq`。
4. **驗證**：每條指令都在 Wally 上跑 directed 與 randomized 測試，結果必須跟 Spike 完全一致。
5. **量 kernel**：在加了自訂指令的 Wally 上量 X1、X2 的 cycle。
6. **合成**：baseline 與加了自訂指令的版本各合成一次，比較面積與 Fmax。

### 10.1 環境

| 項目 | 版本 |
|:--|:--|
| 工作站 | NTHUCAD ic21 / ic22（CentOS 7.9） |
| CV-Wally | `openhwgroup/cvw` commit `90a467c`，config `rv64gc` |
| RTL 模擬器 | Synopsys VCS 2023.03-sp2 |
| 合成 | Synopsys Design Compiler X-2025.06（topographical mode） |
| Cell library | SAED32 EDK 2025（`/theda21_2/SAED32_EDK/SAED32_EDK_2025`），RVT、TT 1.05 V 25°C |

#### 取得 CV-Wally 並套用我們的改動

我們對 CV-Wally 的改動分成兩個 patch，放在 `wally/`：

1. **`cvw-synth.patch`**：合成需要的設定（SAED32 的 SRAM 對應、課程提供的合成腳本、我們新增的合成 config）。baseline 與我們的版本**都要套**。
2. **`cvw-xq.patch`**：三條自訂指令的 RTL。**只有我們的版本要套**。

這樣切的好處是：baseline 與我們的版本之間的差異，剛好就是 `cvw-xq.patch` 的內容，合成出來的面積差不會混進其他東西。

```bash
git clone https://github.com/openhwgroup/cvw.git ~/ca-project/cvw
cd ~/ca-project/cvw
git checkout -b main 90a467c
git apply <repo>/wally/cvw-synth.patch
git commit -am "synth: SAED32 setup, syn_sram_rv64imc config"

# baseline 留在 main，自訂指令另開 xq 分支
git checkout -b xq
git apply <repo>/wally/cvw-xq.patch
git add -A && git commit -m "xq: xqtest, xqmac8, xqrq in MDU"

# 合成時 baseline 需要一份獨立的工作目錄
git clone -b main ~/ca-project/cvw ~/ca-project/cvw-base
```

> 學校工作站上的 git 是 1.8 版，沒有 `git worktree`，所以 baseline 用 `git clone` 另外複製一份。

#### 每次開新的 shell

```bash
bash
source ~/ca-project/wally-env.sh
```

`wally-env.sh` 的內容：

```bash
export WALLY=$HOME/ca-project/cvw
export PATH=$WALLY/bin:$HOME/ca-project/bin:$HOME/.local/bin:$HOME/ca-project/riscv-medany/bin:$HOME/ca-project/riscv/bin:$PATH
export LC_ALL=C
```

1. **`$WALLY/bin` 一定要排在最前面**：toolchain 也附了一支同名的 `elf2hex`，但那是 SiFive 的舊版，參數格式完全不同，排錯順序會在產生 memfile 時失敗。
2. **不要 `source $WALLY/setup.sh`**：它預設工具裝在 `~/riscv`，而且會把 Synopsys 的 license 改成 Harvey Mudd College 的伺服器，學校登入環境原本就已經設好 license 了。

#### CentOS 7 的兩個修正

CV-Wally 的 Python 腳本（`wsim`、`run_vcs`、`elf2hex` 等 32 支）開頭都是 `#!/usr/bin/env -S uv run --script`，但 CentOS 7 的 `env` 太舊，不支援 `-S`，直接執行會失敗。我們的做法：

1. 安裝 uv：`curl -LsSf https://astral.sh/uv/install.sh | sh`
2. 建立一支包裝腳本 `~/ca-project/bin/uvrun`：

   ```bash
   #!/bin/bash
   exec uv run --no-project --script "$@"
   ```

3. 把這 32 支腳本的第一行換成 `#!/usr/bin/env uvrun`。這些改動只是環境修正，不 commit。

> `--no-project` 不能省：少了它，uv 會試著安裝整個 cvw 專案的相依套件，其中 `lief` 在 CentOS 7 上編不過；而 `wsim`、`run_vcs`、`elf2hex` 其實只用到 Python 標準函式庫。

#### 在 Wally 上跑一支 bare-metal 程式

```bash
riscv64-unknown-elf-gcc -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany \
  -O2 -nostdlib -nostartfiles -ffreestanding -fno-tree-loop-distribute-patterns \
  -DPLAT_WALLY -T <repo>/tests/env/link.ld prog.c -o prog.elf
wsim rv64gc $PWD/prog.elf --sim vcs
```

Wally 的 testbench 跟 Spike 使用相同的 HTIF 慣例：寫 `tohost = 1` 代表通過、`(code<<1)|1` 代表失敗，device 1 command 1 是印字元，RAM 從 `0x80000000` 開始，所以期中的程式幾乎不用改就能在 Wally 上跑。

唯一的差別是 **Wally 的 testbench 不會把 `tohost` 清回 0**。Spike 版的印字程式每印一個字元都會等 `tohost` 歸零，放到 Wally 上就會永遠卡在第一個字元。`-DPLAT_WALLY` 就是用來關掉這個等待的；不加這個旗標，編出來的就是原本的 Spike 版。

### 10.2 RTL 實作

#### 整體做法：把兩條指令都放進 MDU

CV-Wally 是 5 級 in-order pipeline（Fetch、Decode、Execute、Memory、Writeback）。我們把兩條自訂指令都放進乘除法單元（MDU），原因是：

1. **MDU 本來就是兩級的結構**：Wally 的乘法器在 Execute 階段算部分積、Memory 階段加總、Writeback 階段寫回。`xqmac8` 的 8 個乘法器加上一棵加法樹，一個 cycle 做不完，剛好適合這種兩級的結構；放進 ALU 反而會拖慢整顆 CPU 的時脈。
2. **相依處理不用改**：只要讓 decoder 把自訂指令當成乘法指令，原本處理 `mul` 的 stall 與 forwarding 就會自動套用。
3. **可以共用乘法器**：`xqrq` 需要一個 32×32 的有號乘法，MDU 裡已經有一個 64×64 乘法器，直接共用就不用多加一顆。

改動的檔案（`cvw-xq.patch`）：

| 檔案 | 改了什麼 |
|:--|:--|
| `src/ieu/controller.sv` | 解碼 custom-0（opcode `0x0b`）；產生 `XqE` 訊號 |
| `src/ieu/ieu.sv`、`src/wally/wallypipelinedcore.sv` | 把 `XqE` 一路接到 MDU |
| `src/mdu/mdu.sv` | 放進 `xqunit`；`xqrq` 時把乘法器的運算元換掉；選擇輸出結果 |
| `src/mdu/mul.sv` | 新增一個 `XqRoundE` 輸入（見下方 `xqrq`） |
| `src/mdu/xqunit.sv`（新檔） | `xqtest`、`xqmac8`、`xqrq` 的資料路徑 |

#### Decoder：讓 pipeline 把自訂指令當成乘法指令

Wally 的 decoder 是一個 `case(OpD)`，每種 opcode 對應一串 24 bit 的控制訊號。我們替 custom-0 加了一個 case，給它跟 `mul`/`div` **完全一樣的控制訊號**，其中最重要的三個：

1. **`BaseRegWriteD = 1`**：要寫回 `rd`。
2. **`ResultSrcD = 011`**：Writeback 階段選 MDU 的結果寫回。
3. **`MDUD = 1`**：這是一條 MDU 指令。

`MDUD = 1` 之後，controller 原本的這一行就會自動處理相依：

```systemverilog
assign MDUStallD = MDUE & MatchDE;   // Execute 階段是 MDU 指令，且下一條要讀它的 rd
```

也就是說，下一條指令如果馬上用到 `xqmac8` 或 `xqrq` 的結果，會停 1 個 cycle，之後從 Writeback 階段 forward 過去。**hazard unit 一行都沒改。**

另外我們多拉了一條 `XqE` 訊號給 MDU。這條是必要的：MDU 本來只看 funct3 決定做哪種乘除法，而 `xqmac8`（funct3 = 001）與 `xqrq`（funct3 = 010）會跟 `mulh`、`mulhsu` 撞在一起。`XqE` 打一拍變成 `XqM` 之後，MDU 在 `XqM = 1` 時改選 `xqunit` 的結果。

合法性的判斷也一併寫進 decoder：只有 funct7 = 0、funct3 是 000/001/010，而且這顆 CPU 是 64 bit、有乘法器時才算合法；其他情況照樣當成 illegal instruction。

#### `xqmac8`：8 個乘法器加一棵加法樹

```
          Execute 階段                          Memory 階段
rs1 ─┬─ 8 個有號 8×8 乘法器 ─ [16 bit 暫存器 ×8] ─ 三層加法樹 ─ sign-extend ─→ rd
rs2 ─┘                                           (17 → 18 → 19 bit)
```

1. **Execute 階段**：用 generate 複製 8 份有號 8×8 乘法器，每個 lane 從 `rs1`、`rs2` 各取一個 byte。運算元必須宣告成 `signed`，否則 −1 會被當成 255。每個乘積在 −16,256 到 +16,384 之間，放得進 16 bit，存進暫存器帶到下一級。
2. **Memory 階段**：兩兩相加，3 層加完。每加一層多 1 bit，8 個乘積的總和在 −130,048 到 +131,072 之間，需要 19 bit；最後 sign-extend 到 64 bit。

時序刻意跟 `mul` 一樣是 2 個 cycle，所以能直接沿用 `mul` 的 stall 與 forwarding。

#### `xqrq`：共用 MDU 的乘法器

```
              Execute 階段                                     Memory 階段
acc ─ << left ─┐                                         ┌─ >>> 31、溢位飽和
               ├─ mux ─ 64×64 乘法器 ─ [部分積暫存器] ─ 加總 ─┤─ 捨入右移
multiplier ────┘             ↑ +2^30                     ├─ + offset
                                                         └─ clamp ─→ rd
descriptor[31:0] ────────────────── [暫存器] ─────────────┘
```

1. **Execute 階段**：`xqunit` 先算出 `x = int32(acc << left)`（跟 TFLM 一樣在 int32 裡環繞），和 sign-extend 過的 `multiplier` 經過一個 mux 送進原本的乘法器，乘法器的 funct3 強制設成 000（一般的 `mul`）。descriptor 的低 32 bit（shift、offset、min、max）存進暫存器帶到下一級。
2. **把捨入常數併進乘法器**：gemmlowp 的 `SaturatingRoundingDoublingHighMul` 在除以 2^31 之前要加一個 nudge（2^30）。我們發現 Wally 乘法器的第 4 個部分積 `PP4E` 在一般 `mul` 時第 30 bit 一定是 0，於是新增 `XqRoundE` 輸入，`xqrq` 時把這個 bit 設成 1。乘法器加總部分積時就順便把 2^30 加進去，輸出直接是 `x·multiplier + 2^30`，**Memory 階段省掉一個 64 bit 加法器**。
3. **Memory 階段**：
   1. **高位乘法**：`v = (x·multiplier + 2^30) >>> 31`。gemmlowp 的定義是正數加 2^30、負數加 1 − 2^30，再除以 2^31 往零截斷；我們推導後發現正負兩種情況整理起來都等於這一行，所以硬體只要一個算術右移。唯一會溢位的輸入是 `x = multiplier = INT32_MIN`，用乘積最高兩個 bit 是否不同來偵測，結果飽和成 INT32_MAX。
   2. **捨入右移**：`(v + 2^(right−1) − (v<0)) >>> right`，也就是四捨五入、遇到一半時遠離零；`right = 0` 時不變。
   3. **加 offset、clamp**：offset 在 int32 裡相加（溢位時環繞），先 clamp 下界再 clamp 上界，最後 sign-extend 到 64 bit。

> 寫 RTL 之前，我們先在 x86 上把這套硬體算法跟 Spike 的 `xqrq.h` 比對了 **2.04 億筆**輸入（shift 在 [−31, 30]），沒有任何一筆不同，確定算法本身正確後才開始寫 RTL。

#### 合法的 shift 範圍

`xqrq` 定義在 shift ∈ [−31, 30]，這正是 TFLM 會產生的範圍。超出這個範圍的行為在 Spike（C 語言的位移超過寬度）與硬體上都沒有定義，測試也只涵蓋這個範圍。

### 10.3 RTL 驗證

| 測試 | 位置 | 測什麼 | 預期輸出 | VCS 時間 |
|:--|:--|:--|:--|--:|
| `t_xqtest` | `tflm/wally/t_xqtest.c` | **接線**：`xqtest` 的基本加法、緊接著使用結果的相依指令、與 `mul` 交錯、結果存回記憶體、迴圈 | `ALL OK` | 短 |
| `t_mul` | `tflm/wally/t_mul.c` | **共用乘法器後，原本的乘法還對不對**：`mul`/`mulh`/`mulhsu`/`mulhu`/`mulw` 各 525 組（15×15 個邊界值 + 300 組亂數），期望值在 x86 上用 `__int128` 算好；每組另外在乘法前面插一條 `xqrq`，確認 2^30 不會漏到下一條乘法 | `pass=3675 fail=0` | 數分鐘 |
| `t_xqmac8` | `tflm/bare/t_xqmac8.c` | **`xqmac8` 的語意**：與期中的 Spike 測試相同的 25 筆 directed 加 10,000 筆 randomized | `pass=10025 fail=0` | 1,165 秒 |
| `t_xqrq` | `tflm/wally/t_xqrq.c` | **`xqrq` 的語意**：與期中 `bare/t_xqrq.cc` 相同的 37 筆 directed 與同一個亂數種子的 10,000 筆，另外加 2 筆 `multiplier = INT32_MIN` 的溢位特例 | `pass=10039 fail=0` | 約 10 分鐘 |

```bash
cd ~/ca-project/wally-work
CFLAGS="-march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany -O2 -nostdlib -nostartfiles \
        -ffreestanding -fno-tree-loop-distribute-patterns -DPLAT_WALLY \
        -T <repo>/tests/env/link.ld"

riscv64-unknown-elf-gcc $CFLAGS <repo>/tflm/wally/t_xqtest.c -o t_xqtest.elf
riscv64-unknown-elf-gcc $CFLAGS <repo>/tflm/bare/t_xqmac8.c  -o t_xqmac8.elf
riscv64-unknown-elf-gcc $CFLAGS <repo>/tflm/wally/t_xqrq.c   -o t_xqrq.elf
riscv64-unknown-elf-gcc $CFLAGS <repo>/tflm/wally/t_mul.c    -o t_mul.elf

for t in t_xqtest t_mul t_xqmac8 t_xqrq; do
  wsim rv64gc $PWD/$t.elf --sim vcs > ${t}_vcs.log 2>&1
  grep -E "pass=|ALL OK|succeeded|FAIL" ${t}_vcs.log
done
```

幾個值得說明的地方：

1. **`t_xqrq` 的 golden 從哪來**：期中的 `t_xqrq.cc` 直接呼叫 TFLM 本體的 `MultiplyByQuantizedMultiplier`，需要 C++ 與 TFLM 的標頭檔。Wally 版為了跟 `t_xqmac8` 一樣用一行 gcc 就能編，golden 改成 Spike `xqrq.h` 的逐行轉錄。因為 Spike 的實作在期中已經對 TFLM 驗證過（10,037 筆全過），所以這裡等於間接對 TFLM 驗證。
2. **多出來的 2 筆**：TFLM 產生的 multiplier 一定是正數，所以期中的 37 筆裡沒有 `multiplier = INT32_MIN`。但這是 `SaturatingRoundingDoublingHighMul` 唯一會溢位的輸入，硬體要照語意處理，所以 Wally 版特別補上這兩筆。
3. **`t_mul` 為什麼重要**：`xqrq` 動到了 Wally 原本的乘法器，就要確認原本的乘法沒有被弄壞。事實上 `mul.sv` 的第一版就寫錯了：加 `XqRoundE` 時位寬多了 1 bit，`xqrq` 本身完全正確，但 `mulhu` 的高位會錯。這是 Verilator lint 的警告抓到的，修掉之後才補上 `t_mul`。

#### 測試真的抓得到錯嗎

只看「全部通過」還不夠，測試也可能根本測不出錯。所以我們故意把 RTL 改壞，確認每一種錯都會被抓到：

| 故意改壞的地方 | 抓到的測試 | 結果 |
|:--|:--|:--|
| `xqmac8` 改成無號乘法 | `t_xqmac8` | 9,994 筆失敗 |
| 拿掉 2^30 nudge | `t_xqrq` | 失敗 |
| 拿掉 INT32_MIN 的溢位飽和 | `t_xqrq` | 失敗（補上 2 筆特例後才抓得到） |
| 捨入改成遇到一半一律進位 | `t_xqrq` | 失敗 |
| 拿掉 `acc << left` | `t_xqrq` | 失敗 |
| `mul.sv` 位寬多 1 bit | `t_mul` | 296 筆失敗 |

另外用 Verilator 的 `-Wall` 對 rv64gc、rv64i、rv32gc、rv32i、rv32e 五種 config 做 lint，全部沒有警告，確認沒有乘法器、或 32 bit 的 config 也能正常產生硬體。

> 功能驗證是在 RTL 層級完成的；合成出來的 netlist 只用來量面積與時脈，沒有做 gate-level 模擬。

### 10.4 Kernel cycle 量測

#### 怎麼量

`bare/Makefile` 的 `bench_wally_run` 會用 `-DPLAT_WALLY` 編譯 microbenchmark，然後用 VCS 在 Wally 上執行。跟 Spike 版的 `bench_run` 一樣，每個 case 都在同一支程式裡跑 TFLM 參考 kernel 與我們的 kernel，逐 byte 比對輸出，並用 `rdinstret` 與 `rdcycle` 同時量指令數與 cycle。形狀與 §6.5 的 Spike 版完全相同。

```bash
cd <repo>/tflm

# B1：在未修改的 Wally 上跑
( export WALLY=$HOME/ca-project/cvw-base
  nohup make -C bare CONFIG=B1 BENCH_FULL=1 bench_wally_run > bench_B1_full.log 2>&1 & )

# X1、X2：在加了自訂指令的 Wally 上跑
( export WALLY=$HOME/ca-project/cvw
  nohup make -C bare CONFIG=X1 BENCH_FULL=1 bench_wally_run > bench_X1_full.log 2>&1 & )
( export WALLY=$HOME/ca-project/cvw
  nohup make -C bare CONFIG=X2 BENCH_FULL=1 bench_wally_run > bench_X2_full.log 2>&1 & )
```

1. **`BENCH_FULL=1` 不能省**：不加的話會用縮小的形狀（2×2×192 這類），那是開發 RTL 時用來快速確認的版本，只要幾分鐘就跑完。
2. **完整形狀與縮小版編到不同的資料夾**（`build/bench-wally-<CONFIG>-full/`）：兩者只差編譯旗標，`make` 只比對檔案時間，如果共用資料夾，換旗標後不會重新編譯，會默默沿用舊的執行檔。
3. **`WALLY` 要分開設**：B1 要跑在未修改的 Wally 上，X1、X2 跑在加了自訂指令的 Wally 上。`cvw-base` 也要做 §10.1 的 shebang 修正，並且先 `source wally-env.sh`，否則會找不到 `wsim` 或 `uvrun`。

RTL 模擬非常慢，VCS 大約每秒只能跑 5 千到 7 千條指令，每個配置約 1.2 億條指令，**要跑約 5 小時**。三個配置可以同時跑。

> 整個模型一次跑完的話，X2（14 億條指令）用 VCS 要約 3 天、B1（40 億條）約 9 天，所以另外用切段平行的方式跑，見下面的「整個模型 end-to-end」。

#### 結果

B1 在未修改的 Wally 上量，X1、X2 在加了自訂指令的 Wally 上量。所有 case 的輸出都與 TFLM 參考 kernel 位元一致。

| case | 實作 | 指令數 | cycle | cycle / 工作單位 | CPI |
|:--|:--|--:|--:|--:|--:|
| 1×1 7×7×192→64（602,112 MAC） | TFLM 參考 | 6,267,559 | 6,336,821 | 10.524 | 1.011 |
| | B1 | 5,028,838 | 5,077,518 | 8.432 | 1.009 |
| | X1 | 880,192 | 925,027 | 1.536 | 1.050 |
| | **X2** | 738,692 | **758,612** | **1.259** | 1.026 |
| 1×1 14×14×48→48（451,584 MAC） | TFLM 參考 | 5,255,697 | 5,426,859 | 12.017 | 1.032 |
| | B1 | 4,249,145 | 4,356,146 | 9.646 | 1.025 |
| | X1 | 1,117,417 | 1,203,229 | 2.664 | 1.076 |
| | **X2** | 690,900 | **731,635** | **1.620** | 1.058 |
| depthwise 14×14×240 3×3（423,360 MAC） | TFLM 參考 | 12,235,618 | 12,820,841 | 30.283 | 1.047 |
| | B1 | 7,147,449 | 8,317,132 | 19.645 | 1.163 |
| | X1（程式同 B1） | 7,147,449 | 8,289,570 | 19.580 | 1.159 |
| | **X2** | 4,880,609 | **5,589,099** | **13.201** | 1.145 |
| depthwise 28×28×96 3×3（677,376 MAC） | TFLM 參考 | 19,813,854 | 20,726,316 | 30.597 | 1.046 |
| | B1 | 10,294,521 | 12,078,679 | 17.831 | 1.173 |
| | X1（程式同 B1） | 10,294,521 | 12,034,891 | 17.766 | 1.169 |
| | **X2** | 6,561,227 | **7,551,044** | **11.147** | 1.150 |
| requantize（1,000,000 個輸出） | 軟體 | 53,312,515 | 61,781,493 | 61.781 / 輸出 | 1.158 |
| | **`xqrq`** | 11,000,014 | **14,000,059** | **14.000 / 輸出** | 1.272 |

（TFLM 參考列取自 B1 那次；requantize 的兩列取自 X2 那次，同一支程式裡同時量到。）

加速比：

| case | X1 / B1 指令 | X1 / B1 cycle | X2 / X1 指令 | X2 / X1 cycle | X2 / B1 指令 | **X2 / B1 cycle** |
|:--|--:|--:|--:|--:|--:|--:|
| 1×1 K=192 | 5.71x | 5.49x | 1.19x | 1.22x | 6.81x | **6.69x** |
| 1×1 K=48 | 3.80x | 3.62x | 1.62x | 1.64x | 6.15x | **5.95x** |
| depthwise 14×14×240 | 1.00x | 1.00x | 1.46x | 1.48x | 1.46x | **1.49x** |
| depthwise 28×28×96 | 1.00x | 1.00x | 1.57x | 1.59x | 1.57x | **1.60x** |
| requantize | | | | | 4.85x | **4.41x** |

相對 TFLM 參考 kernel（X2 那次的參考列），X2 的 cycle 加速為 **8.34x / 7.38x / 2.37x / 2.84x**。

#### 數據分析

1. **RTL 與 Spike 的指令數對得起來**：Wally 上量到的每 MAC 指令數與 §6.5 的 Spike 數字幾乎相同。X1 的四個 case（1.461 / 2.474 / 16.882 / 15.197）與 X2 的 depthwise、requantize（11.528 / 9.686 / 11.000）完全一致；只有 X2 的兩個 1×1 略多（1.226 vs 1.221、1.529 vs 1.508），來自 `-DPLAT_WALLY` 讓編譯器產生的程式碼稍有不同。這表示 Spike 上的 ISA 分析與 RTL 上的 cycle 量測，執行的確實是同一份程式。
2. **ISA 改善與微架構改善不一樣**：X1 的指令加速比 cycle 加速大（K=192：5.71x vs 5.49x），CPI 從 1.009 升到 1.050。原因不是 `xqmac8` 造成 stall，而是指令數變成原本的 1/6，而 cycle 減指令數的「額外 cycle」幾乎沒變（B1 48,680、X1 44,835），分母變小、佔比就變大了。
3. **X2 反過來，cycle 加速比指令加速大**（K=48：1.64x vs 1.62x；depthwise：1.48x vs 1.46x、1.59x vs 1.57x）。被 `xqrq` 取代的軟體再量化本身 CPI 就高（requantize 軟體版 1.16，裡面有 `mulh` 結果馬上被用到的 stall 和大量分支），換成一條指令後省下的 cycle 比省下的指令還多。額外 cycle 也跟著大幅下降：K=192 從 44,835 降到 19,920，depthwise 14×14×240 從 1,142,121 降到 708,490。
4. **depthwise 的 CPI 偏高**：我們的 depthwise kernel 在 B1、X1、X2 的 CPI 都在 1.15 到 1.17 之間，但同一次量測、同一份資料上 TFLM 參考 kernel 的 CPI 只有 1.05 到 1.08。兩者讀的是同樣大小的資料，所以這不只是資料放不下 16 KB 的 D-cache，比較可能與我們 kernel 的存取方式有關（8 個 channel 交錯讀取、內部與邊界像素走不同路徑），目前沒有進一步驗證。
5. **requantize 的 CPI 1.27**：每個輸出多出 3 個 cycle（3,000,045 / 1,000,000），其中 2 個 cycle 來自反組譯看到的兩個 stall（`ld` 緊接 `xqrq` 的 load-use stall、`xqrq` 緊接 `addw` 的 MDU stall），剩下約 1 個 cycle 的來源還沒查出來。這個迴圈裡的 `addw` 是 benchmark 用來算 checksum 的，實際 kernel 不會這樣寫。
6. **佈局效應**：depthwise 在 B1 與 X1 的程式碼完全相同，cycle 卻有不到 1% 的差異（8,317,132 vs 8,289,570）；TFLM 參考的 cycle 在三次量測之間也有約 1% 到 3% 的浮動。這來自整支程式在記憶體中的位置不同（對齊、cache、分支預測），所以我們只拿同一次量測裡、或程式碼確定有差異的數字互相比較。

#### 反組譯：`xqmac8` 會不會 stall

`xqmac8` 的結果要 2 個 cycle 才出來，下一條指令如果馬上用到就會停 1 個 cycle。我們反組譯 X1 的 1×1 conv 內層迴圈：

```
ld     a5, 0(a4)         # 8 個 weight
addi   a4, a4, 8
ld     a3, 0(a2)         # 8 個 activation
addi   a2, a2, 8
xqmac8 a3, a3, a5        # Σ w·a
xqmac8 a5, a5, s7        # Σ w（s7 = 0x0101010101010101）
add    a6, a6, a3        # 累加 Σ w·a
add    a0, a0, a5        # 累加 Σ w
bne    a4, s6, loop
```

每條 `xqmac8` 跟用到它結果的 `add` 中間都隔了一條指令，兩條 `xqmac8` 剛好互相填補對方的空檔；`ld` 與使用它的指令也隔了一條。編譯器自然排成這樣，**不需要手動調整，內層迴圈沒有任何 stall**。

`xqrq` 就沒這麼幸運：1×1 conv 每個輸出的 `xqrq` 下一條就是 `sb`；depthwise 展開的 8 條 `xqrq` 裡有 3 條下一條就是 `sb`，另有 3 條的 descriptor 是前一條 `ld` 剛載入的。這些 stall 加起來約佔 kernel cycle 的 1%，不值得為它改 pipeline 或手動重排。

> GNU objdump 不認得自訂指令，會把它們顯示成 `.insn 4, 0x...`。辨認方式：opcode 是 `0x0b`，funct3 = 1 是 `xqmac8`、2 是 `xqrq`。

#### 整個模型 end-to-end

單獨量 kernel 看不出整個模型快多少，所以我們也在 RTL 上量了完整的一次推論。VCS 太慢，沒辦法一次跑完，做法是把它切成很多段平行跑，再把 cycle 加起來：

1. **切段**：`ckpt` 內含一個指令層級的模擬器，先把完整的程式跑一遍，在每個 operator 開頭切一刀，太長的 operator 再從迴圈開頭切開，每段最多 3 千萬條指令。
2. **執行**：每段從正確的暫存器與記憶體狀態開始，在 VCS 上跑 Wally 的 RTL。cycle 數全部來自 RTL。
3. **檢查**：每段結束時比對 31 個暫存器、這段寫過的所有記憶體頁、已完成的指令數，全部一致才算數。B1 的 1,134 段與 X2 的 393 段全部通過。

```bash
# 1. 產生用真實圖片當輸入的執行檔（bare/build/<CONFIG>/nn_bare）
cd <repo>/tflm && bash scripts/verify_image.sh B1 X2

# 2. 切段
cd <repo>/tools/e2e
gcc -std=gnu99 -O2 -o ckpt ckpt.c
./ckpt split ../../tflm/bare/build/B1/nn_bare B1     # 1,134 段
./ckpt split ../../tflm/bare/build/X2/nn_bare X2     # 393 段

# 3. 平行執行（-j 是同時跑幾個 VCS；中斷後重下同一行會接著跑）
nohup bash run_slices.sh X2 ~/ca-project/cvw      -j 16 > X2.log 2>&1 &
nohup bash run_slices.sh B1 ~/ca-project/cvw-base -j 32 > B1.log 2>&1 &

# 4. 看進度、加總
bash sum_slices.sh B1 X2
```

B1 跑在未修改的 Wally 上，X2 跑在加了自訂指令的 Wally 上。範圍是 `Invoke`（不含 `AllocateTensors`）：

| 類別 | B1 cycle | X2 cycle | 占 X2 | cycle 加速 | B1 CPI | X2 CPI |
|:--|--:|--:|--:|--:|--:|--:|
| 1×1 conv（32 層） | 3,081,613,639 | 594,424,222 | 36.3% | 5.18x | 1.037 | 1.211 |
| depthwise（16 層） | 553,183,546 | 422,658,677 | 25.8% | 1.31x | 1.190 | 1.209 |
| 3×3 stem（1 層） | 573,430,021 | 580,126,419 | 35.4% | 0.99x | 1.101 | 1.113 |
| 其他（15 個） | 40,425,781 | 41,172,960 | 2.5% | 0.98x | 1.032 | 1.051 |
| **整個模型** | **4,248,652,987** | **1,638,382,278** | 100% | **2.593x** | **1.063** | **1.170** |

逐層的數字在 `results/e2e/e2e_result.txt`。

1. **整個模型的加速比 kernel 小**：stem 與其他 15 個 operator 沒有加速，光 stem 就占了 X2 的 35.4%。只看有加速的 48 層是 3.57x。
2. **指令少 2.85x，cycle 只少 2.59x**：CPI 從 1.063 升到 1.170，主要來自 1×1 conv。權重不超過 9.6 KB 的 10 層 CPI 是 1.13 到 1.15，權重超過 16 KB D-cache 的 22 層是 1.24 到 1.26。這指向權重的 cache miss，但我們沒有讀 cache 計數器；小層的 CPI 也比單獨量 kernel 時（1.03 到 1.06）高，原因還沒查出來。
3. **depthwise 看 kernel 大小**：3×3 的層快 1.39x 到 1.72x，5×5 的層只快 1.10x 到 1.23x。5×5 每個輸出要做 25 次 MAC，再量化佔的比例比較小，`xqrq` 能幫的就少。
4. **stem 兩邊的指令完全相同，cycle 卻差 1.2%**，所以這個大小的差異不要解讀。

> **這是各段 RTL cycle 的加總，不是一次連續執行。** 每段開始時 cache 與分支預測器是空的，會多算一點。我們用一個小模型（person_detect）在 Verilator 上比較「一次跑完」與「切段加總」：B1 多 0.067%、X2 多 0.053%，加速比 2.2242x 對 2.2245x。
>
> 輸入是真實圖片（grace_hopper），與 §6.1 的種子 0 不同，指令數差不到 0.003%。
>
> 模擬用的 main memory 沒有額外延遲（`RAM_LATENCY = 0`），換成真實的記憶體，CPI 會更高。

### 10.5 合成

#### 課程的合成 config 沒有 MDU

課程 tutorial 用的 config 是 `syn_sram_rv64gc_noAtomic`，但它一路從 `syn_sram_rv64gc_noMulDiv` 衍生下來，**`M_SUPPORTED` 與 `ZMMUL_SUPPORTED` 都是 0**。Wally 只在有乘法器時才會產生 MDU，所以用這個 config 合成，整個 MDU 連同 `xqmac8`、`xqrq` 都不存在，baseline 與我們的版本會合出一模一樣的結果。

因此我們在 `config/derivlist.txt` 新增了 `syn_sram_rv64imc`：

```
deriv syn_sram_rv64imc syn_sram_rv64gc_noFPU
ZAAMO_SUPPORTED     0
ZALRSC_SUPPORTED    0
ZBA_SUPPORTED       0
...（ZBB、ZBS、ZBC、ZBKB、ZBKC、ZBKX、ZKND、ZKNE、ZKNH、ZICOND、ZCB 同樣設為 0）
```

跟 tutorial 的 config 比：

1. **一樣的地方**：cache（I/D 各 16 KB、4-way）、分支預測器、SRAM 完全相同，所以 tutorial 提供的 SRAM 對應可以直接用；atomic 也一樣關掉。
2. **不一樣的地方**：保留 M（乘法器），並額外關掉 B、K（含 AES 加密單元）、Zicond、Zcb，讓核心更接近我們的目標 RV64IMC，面積增加的比例才有意義。

#### 其他合成設定

1. **SRAM**：cache 與分支預測器裡的記憶體用 SAED32 的 SRAM macro 拼出來。SAED32 只提供幾種固定大小的 macro，例如 cache 要 64×128 bit，但 macro 只有 64×8，就把 16 個並排；分支目標表要 1024×68 bit，就用 128×32 的 macro 疊 8 組、每組並排 3 個。這 4 個對應沿用 tutorial 提供的程式碼，但 `else` 分支保留 cvw 原本的寫法，因為 tutorial 的版本少了幾個 port。
2. **合成腳本**：`synthDC/.synopsys_dc.setup` 與 `synthDC/scripts/synth.tcl` 使用課程提供的版本，開啟 NTHUCAD 的路徑設定。
3. **合成範圍**：合成的是 `wallypipelinedcore`，也就是 core 本身（含 cache 與分支預測器），不含 uncore 與 main memory。main memory 在 RTL 模擬裡本來就是一個行為模型。

#### 執行

```bash
export SAED32=/theda21_2/SAED32_EDK/SAED32_EDK_2025
for f in 450 500 1000; do
  for d in cvw-base cvw; do
    ( export WALLY=$HOME/ca-project/$d
      cd $WALLY && derivgen.pl          # 產生 config/deriv/（不在 git 裡）
      cd $WALLY/synthDC
      nohup make synth DESIGN=wallypipelinedcore CONFIG=syn_sram_rv64imc TECH=saed32psyn \
        FREQ=$f USESRAM=1 MAXOPT=1 SAIFPOWER=0 > synth_${d}_$f.log 2>&1 & )
  done
done
```

> **兩邊的 `WALLY` 一定要分開設**：`wrapperGen.py` 是用 `$WALLY/src` 去找 core 的原始碼，設錯會兩邊都合到同一份 RTL。

每次合成約 67 分鐘。結果放在 `synthDC/runs/` 底下，資料夾名稱包含頻率與 git hash，baseline 與我們的版本不會互相覆蓋。

#### 結果

面積單位 µm²。Fmax = 1000 / (週期 − slack) MHz；slack 為正時 DC 達標後就不再繼續加速，算出來的是下限。

| 目標頻率 | 版本 | 組合邏輯 | 暫存器 | 邏輯合計 | SRAM macro | 總面積 | slack (ns) | Fmax |
|--:|:--|--:|--:|--:|--:|--:|--:|--:|
| 450 MHz | baseline | 252,344 | 76,841 | 329,185 | 3,046,655 | 3,375,840 | +0.000015 | ≥ 450 |
| | 自訂指令 | 256,432 | 78,281 | 334,713 | 3,046,655 | 3,381,368 | 0.000000 | ≥ 450 |
| 500 MHz | baseline | 255,213 | 76,741 | 331,954 | 3,046,655 | 3,378,609 | −0.051470 | 487.5 |
| | 自訂指令 | 271,804 | 78,364 | 350,168 | 3,046,655 | 3,396,823 | −0.051365 | 487.5 |
| 1000 MHz | baseline | 260,537 | 77,023 | 337,560 | 3,046,655 | 3,384,215 | −1.067855 | 483.6 |
| | 自訂指令 | 268,340 | 79,927 | 348,267 | 3,046,655 | 3,394,923 | −1.103803 | 475.3 |

加上自訂指令後的面積增加：

| 目標頻率 | 邏輯面積 | 總面積（含 SRAM） |
|--:|--:|--:|
| **450 MHz（兩邊都達標）** | **+5,528（+1.68%）** | **+0.16%** |
| 500 MHz | +18,214（+5.49%） | +0.54% |
| 1000 MHz | +10,707（+3.17%） | +0.32% |

#### 數據分析

1. **原版 Wally 在 SAED32 上本來就跑不到 1 GHz**：課程 tutorial 用 `FREQ=1000` 是為了逼 DC 盡全力最佳化，再用 slack 反推實際能跑多快。未修改的 Wally 實際約 484 MHz，最長路徑是 cache SRAM 的讀取。
2. **Fmax 沒有下降**：在 1000 MHz 的目標下，我們的版本慢了 1.7%，最長路徑變成乘法器（終點是乘法器的部分積暫存器 `PP1M`），因為 `xqrq` 共用乘法器，在前面多了一級 mux。但在接近實際頻率的 500 MHz 目標下重新合成，兩邊的 slack 只差 0.0001 ns，**Fmax 都是 487.5 MHz**。1000 MHz 那 1.7% 是在達不到的目標下，DC 每次最佳化結果不同所造成的變動。
3. **面積採用 450 MHz 的數字**：面積增加會隨合成目標在 1.7% 到 5.5% 之間變動。目標設得太高時，DC 為了拚時脈會把 cell 換成大顆的，兩個版本換的量又不一致；500 MHz 時兩邊都只差一點點沒達標，這個效應最明顯。450 MHz 兩邊都達標，比較的是設計本身的成本。
4. **SRAM 佔總面積約 90%**：兩個版本的 SRAM 完全相同，所以含 SRAM 的總面積只增加 0.16%；只看邏輯則是 1.68%，這比較能反映自訂指令本身的代價。
5. **共用乘法器的取捨**：`xqrq` 共用 MDU 的 64×64 乘法器，省下了一顆 32×32 乘法器的面積；代價只是乘法器前面多一級運算元 mux，而在 500 MHz 的合成結果裡，這一級 mux 沒有影響 Fmax。

#### speedup / area

兩個版本的 Fmax 相同，所以時間加速就等於 cycle 加速（X2 跑在加了自訂指令的 Wally 上，B1 跑在原版 Wally 上）。面積比取 450 MHz：

| kernel | cycle 加速 | ÷ 邏輯面積比 1.0168 | ÷ 總面積比 1.0016 |
|:--|--:|--:|--:|
| 1×1 K=192 | 6.69x | **6.58** | 6.68 |
| 1×1 K=48 | 5.95x | **5.86** | 5.94 |
| depthwise 14×14×240 | 1.49x | **1.46** | 1.49 |
| depthwise 28×28×96 | 1.60x | **1.57** | 1.60 |
| requantize（`xqrq` vs 軟體） | 4.41x | **4.34** | 4.41 |
| 整個模型 | 2.59x | **2.55** | 2.59 |

### 10.6 記憶體使用的變化

§6.1 的 `.text` 已經列出程式碼大小；這裡補上靜態資料（`.bss`）的變化，這也是自訂指令的代價之一：

| 配置 | `.text` | `.rodata` | `.bss` |
|:--|--:|--:|--:|
| B0 | 121,782 | 5,608,428 | 1,757,216 |
| B1 | 116,912 | 5,608,396 | 1,757,216 |
| X1 | 117,078 | 5,608,396 | 2,166,816 |
| X2 | 116,466 | 5,608,396 | 2,191,392 |

1. **X1 多了 409,600 byte**：`conv_xq.cc` 的 `g_wbuf`。`xqmac8` 需要把 weight 重新排列成每 8 個一組的交錯格式，初始化時排一次，存在這個靜態 buffer。
2. **X2 再多 24,576 byte**：`g_rq_conv` 與 `g_rq_dw` 各存 1,536 個 64 bit 的 `xqrq` descriptor，每個輸出 channel 一個。
3. **`.rodata`** 主要是模型本身，四個配置相同。

### 10.7 期末結論與下一個瓶頸

#### 結論

1. **自訂指令真的帶來 cycle 的加速**：在 CV-Wally 的 RTL 上，X2 相對 B1 整個模型快了 2.59x；單看 kernel，1×1 conv 快了 6.69x / 5.95x、depthwise 快了 1.49x / 1.60x、再量化快了 4.41x，而且 `xqmac8` 在內層迴圈完全沒有造成 stall。
2. **硬體代價很小**：邏輯面積增加 1.68%（含 SRAM 只有 0.16%），Fmax 維持在 487.5 MHz。
3. **把兩條指令放進 MDU 是正確的選擇**：decoder 只要把它們當成乘法指令，stall、forwarding、寫回全部沿用；`xqrq` 共用乘法器、捨入常數併進部分積，省下一顆乘法器和一個 64 bit 加法器。

#### 下一個瓶頸

1. **3×3 stem conv**：它在 X2 佔了 37.2% 的指令（§6.3）與 35.4% 的 cycle（§10.4），卻只有 2.81% 的 MAC。這是軟體問題，結構上同樣可以改寫成用 `xqmac8`。
2. **depthwise conv**：佔 X2 的 25.8% cycle，kernel 只快了 1.49x / 1.60x、整個模型裡合計只快 1.31x，遠低於 1×1 conv，而且 CPI（約 1.15）比同一次量測的參考實作（約 1.08）高。depthwise 不沿 channel 加總，無法使用 `xqmac8`，目前只有 `xqrq` 幫得上忙。
3. **1×1 conv 內層迴圈的位址與迴圈指令**：上面的反組譯裡，9 條指令有 2 條 `addi` 只是在移動指標、1 條 `bne` 是迴圈控制，真正在做運算的只有 2 條 `xqmac8` 和 2 條 `add`。對應規格書的 Post-Increment Load（把 `ld` 與 `addi` 合併）與 Hardware Loops（拿掉 `bne`）。其中 Post-Increment Load 需要一次寫回兩個暫存器（讀到的資料與新的指標），而 Wally 的暫存器檔只有一個寫入埠，跟我們當初把 `xqmac8` 改成不累加、避免第三個讀取埠是同一類的取捨。
