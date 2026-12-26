# 實驗重現步驟

本檔說明期末的 RTL 模擬（CV-Wally + VCS）與邏輯合成（Design Compiler + SAED32）怎麼重跑。Spike 上的整個模型量測（B0/B1/X1/X2 指令數、指令組成、BITEXACT 驗證）見 `README.md`。

量測數字整理在 `results/rtl_results.md`。

---

## 1. 環境

| 項目 | 版本 / 位置 |
|---|---|
| 伺服器 | NTHUCAD ic21 / ic22（CentOS 7.9） |
| CV-Wally | openhwgroup/cvw commit `90a467c` |
| RTL 模擬器 | Synopsys VCS 2023.03-sp2 |
| 合成 | Synopsys Design Compiler X-2025.06（topographical mode） |
| Cell library | SAED32 EDK 2025（`/theda21_2/SAED32_EDK/SAED32_EDK_2025`），RVT，TT 1.05 V 25°C |
| RISC-V toolchain | `riscv64-unknown-elf-gcc`（medany） |

### 1.1 取得 cvw 並套用改動

```bash
git clone https://github.com/openhwgroup/cvw.git ~/ca-project/cvw
cd ~/ca-project/cvw
git checkout -b main 90a467c        # 若預設分支已是 main 且在 90a467c，可略過
git apply ~/ca-project/repo/wally/cvw-synth.patch
git commit -am "synth: SAED32 setup, syn_sram_rv64imc config"

# baseline 留在 main；xq 版本另開分支
git checkout -b xq
git apply ~/ca-project/repo/wally/cvw-xq.patch
git add -A && git commit -m "xq: xqtest, xqmac8, xqrq in MDU"
```

兩個 patch 的內容見 `wally/README.md`。baseline 與 xq 版本的差別只有 `cvw-xq.patch`。

### 1.2 每次開新 shell

```bash
bash
source ~/ca-project/wally-env.sh
```

`wally-env.sh`：

```bash
export WALLY=$HOME/ca-project/cvw
export PATH=$WALLY/bin:$HOME/ca-project/bin:$HOME/.local/bin:$HOME/ca-project/riscv-medany/bin:$HOME/ca-project/riscv/bin:$PATH
export LC_ALL=C
```

`$WALLY/bin` 要排在最前面，否則會先找到 toolchain 附的舊版 `elf2hex`。不要 `source $WALLY/setup.sh`，它會把 license 改成 HMC 的伺服器。

### 1.3 CentOS 7 的修正

cvw 的 Python 腳本用 `#!/usr/bin/env -S uv run --script`，CentOS 7 的 `env` 不支援 `-S`：

1. 安裝 uv：`curl -LsSf https://astral.sh/uv/install.sh | sh`
2. 建立 `~/ca-project/bin/uvrun`：
   ```bash
   #!/bin/bash
   exec uv run --no-project --script "$@"
   ```
3. 把 cvw 裡 32 個腳本的 shebang 改成 `#!/usr/bin/env uvrun`（這些改動不 commit）。

`--no-project` 是必要的，否則 uv 會安裝整個 cvw 的相依套件，其中 `lief` 在 CentOS 7 編不過。

伺服器上的 git 是 1.8，沒有 `git worktree`；baseline 用 `git clone -b main ~/ca-project/cvw ~/ca-project/cvw-base` 另外複製一份。

---

## 2. RTL 驗證（xq 分支）

測試程式都是 bare-metal C，用一行 gcc 編譯，在 Wally rv64gc 上跑：

```bash
cd ~/ca-project/wally-work
CFLAGS="-march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany -O2 -nostdlib -nostartfiles \
        -ffreestanding -fno-tree-loop-distribute-patterns -DPLAT_WALLY \
        -T $HOME/ca-project/repo/tests/env/link.ld"

riscv64-unknown-elf-gcc $CFLAGS ~/ca-project/repo/tflm/wally/t_xqtest.c  -o t_xqtest.elf
riscv64-unknown-elf-gcc $CFLAGS ~/ca-project/repo/tflm/bare/t_xqmac8.c   -o t_xqmac8.elf
riscv64-unknown-elf-gcc $CFLAGS ~/ca-project/repo/tflm/wally/t_xqrq.c    -o t_xqrq.elf
riscv64-unknown-elf-gcc $CFLAGS ~/ca-project/repo/tflm/wally/t_mul.c     -o t_mul.elf

for t in t_xqtest t_mul t_xqmac8 t_xqrq; do
  wsim rv64gc $PWD/$t.elf --sim vcs > ${t}_vcs.log 2>&1
  grep -E "pass=|ALL OK|succeeded|FAIL" ${t}_vcs.log
done
```

| 測試 | 內容 | 期望結果 | VCS CPU 時間 |
|---|---|---|--:|
| `t_xqtest` | decoder→MDU 接線、相依指令、與 mul 交錯 | `ALL OK` | 短 |
| `t_mul` | mul/mulh/mulhsu/mulhu/mulw 各 525 組（期望值在 host 上用 `__int128` 算好），每組另在 xqrq 後接乘法 | `pass=3675 fail=0` | 數分鐘 |
| `t_xqmac8` | 25 筆 directed + 10,000 筆 random，golden 為 C 參考 | `pass=10025 fail=0` | 1,165 s |
| `t_xqrq` | 37 筆 directed（同 `bare/t_xqrq.cc`）+ 2 筆 `mult = INT32_MIN` + 10,000 筆 random（同種子），golden 為 Spike `xqrq.h` 的轉錄 | `pass=10039 fail=0` | 約 10 分鐘 |

`-DPLAT_WALLY`：Wally 的 testbench 不會把 `tohost` 清回 0，所以印字時不等它歸零。不加這個旗標就是 Spike 版。

測試時間較長，建議放背景：`nohup wsim ... > log 2>&1 &`。

---

## 3. Kernel 量測（B1 / X1 / X2）

`tflm/bare/Makefile` 的 `bench_wally_run` 以 `-DPLAT_WALLY -DBENCH_QUICK` 編譯 microbenchmark，在 Wally 上用 VCS 執行。每個 case 同時跑 TFLM 參考 kernel 與本專案的 kernel，比對輸出位元一致，並用 `rdinstret` / `rdcycle` 量指令數與 cycle。

```bash
cd ~/ca-project/repo/tflm

# B1：在未修改的 Wally（main 分支）上跑
export WALLY=$HOME/ca-project/cvw-base
nohup make -C bare CONFIG=B1 bench_wally_run > bench_B1_wally.log 2>&1 &

# X1、X2：在 xq 分支上跑
export WALLY=$HOME/ca-project/cvw
nohup make -C bare CONFIG=X1 bench_wally_run > bench_X1_wally.log 2>&1 &
nohup make -C bare CONFIG=X2 bench_wally_run > bench_X2_wally.log 2>&1 &
```

每個約 9 分鐘（VCS CPU 時間 517 s）。結果：

```bash
grep -v "^make" bench_X2_wally.log | sed -n '/=== kernel/,/succeeded/p'
```

BENCH_QUICK 的形狀（channel 數取自模型，空間大小縮小）：

| case | 形狀 | 工作量 |
|---|---|---|
| 1×1 conv（K 大） | 2×2×192 → 2×2×64 | 49,152 MAC |
| 1×1 conv（中段） | 4×4×48 → 4×4×48 | 36,864 MAC |
| depthwise 3×3 | 8×8×48 | 27,648 MAC |
| requantize | 5,000 個輸出 | |

報告使用的是完整形狀，加 `BENCH_FULL=1`（編到 `build/bench-wally-<CONFIG>-full/`，每個配置約 5 小時）：

```bash
( export WALLY=$HOME/ca-project/cvw-base
  nohup make -C bare CONFIG=B1 BENCH_FULL=1 bench_wally_run > bench_B1_full.log 2>&1 & )
( export WALLY=$HOME/ca-project/cvw
  nohup make -C bare CONFIG=X1 BENCH_FULL=1 bench_wally_run > bench_X1_full.log 2>&1 & )
( export WALLY=$HOME/ca-project/cvw
  nohup make -C bare CONFIG=X2 BENCH_FULL=1 bench_wally_run > bench_X2_full.log 2>&1 & )
```

反組譯（確認 xqmac8 / xqrq 與使用其結果的指令的排列）：

```bash
riscv64-unknown-elf-objdump -d bare/build/bench-wally-X2/bench.elf \
  | grep -B8 -A6 -E "\.insn\s+4, 0x[0-9a-f]{4}[2a][0-9a-f]{2}b"     # funct3=2：xqrq
```

GNU objdump 不認得自訂指令，會顯示成 `.insn 4, 0x...`；opcode 為 `0x0b`，funct3 = 1 是 xqmac8、2 是 xqrq。

### 3.1 整個模型 end-to-end（切段平行）

VCS 約每秒 5 千到 7 千條指令，X2 整個模型（14 億條）一次跑完約需 3 天，B1（40 億條）約 9 天。`tools/e2e/` 把同一支程式切成許多段平行跑，再加總 cycle。

```bash
source ~/ca-project/wally-env.sh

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

確認事項：

- `ckpt split` 要印出 `BITEXACT`、離開碼 0，最後出現「切成 N 段」。離開碼印出之後還會再跑兩遍，中間沒有輸出。
- 輸入為 `grace_hopper` 圖片時，Invoke 是 B1 3,996,584,211 條、X2 1,400,397,088 條。
- `cvw` 要在 `xq` 分支；`cvw-base` 是未修改的版本，也要做 §1.3 的 shebang 修正。
- `sum_slices.sh` 只在所有段都完成、而且結束狀態檢查都通過（`e=0`）時才印總數。
- 中途要停：`pkill -u $USER -f run_slices.sh; pkill -u $USER sim_out`。
- 每一段佔一個 VCS 授權，授權不夠時會排隊等。

| 檔案 | 用途 |
|---|---|
| `ckpt.c` | 指令層級模擬器：執行完整程式、切段、產生每段的 ELF |
| `run_slices.sh` | 用 `wsim --sim vcs` 平行執行，可續跑 |
| `sum_slices.sh` | 進度、逐層表、總 cycle 與加速比 |
| `stub.S`、`stub.c` | 每段的啟動與結束檢查程式的原始碼（機器碼已嵌在 `ckpt.c`，執行時不需要） |

結果在 `results/e2e/`。`<CONFIG>.cycles.txt` 每行一段：`i` 段號、`c` cycle、`n` 指令數、`e` 檢查結果（0 為通過）。

---

## 4. 邏輯合成

### 4.1 設定（已包含在 `wally/cvw-synth.patch`）

依課程 `Workstation_EDA_Tutorial.md` §4，另有兩處不同：

1. **Config**：tutorial 的 `syn_sram_rv64gc_noAtomic` 衍生自 `noMulDiv`，`M_SUPPORTED = ZMMUL_SUPPORTED = 0`，Wally 不會產生 MDU，自訂指令也不存在。改用新增的 `syn_sram_rv64imc`：
   ```
   deriv syn_sram_rv64imc syn_sram_rv64gc_noFPU
   ZAAMO_SUPPORTED 0, ZALRSC_SUPPORTED 0,
   ZBA/ZBB/ZBS/ZBC/ZBKB/ZBKC/ZBKX/ZKND/ZKNE/ZKNH/ZICOND/ZCB_SUPPORTED 0
   ```
   保留 M，關掉 atomic、B、K、Zicond、Zcb，接近目標 RV64IMC。cache（I/D 各 16 KB、4-way）、分支預測器、SRAM 與 tutorial 的 config 相同。
2. **SRAM wrapper**：4 個 wrapper 只加 tutorial 的 `ifdef SAED32_SRAM` 分支，`else` 保留 cvw 原本的 TSMC 例化（tutorial 版少了 `RTSEL/WTSEL/VG/VS` port）。

`synthDC/scripts/synth.tcl` 與 `.synopsys_dc.setup` 使用課程提供的版本（NTHUCAD 段落開啟）。

### 4.2 執行

```bash
export SAED32=/theda21_2/SAED32_EDK/SAED32_EDK_2025
for f in 450 500 1000; do
  for d in cvw-base cvw; do
    ( export WALLY=$HOME/ca-project/$d
      cd $WALLY && derivgen.pl          # 產生 config/deriv/（被 .gitignore）
      cd $WALLY/synthDC
      nohup make synth DESIGN=wallypipelinedcore CONFIG=syn_sram_rv64imc TECH=saed32psyn \
        FREQ=$f USESRAM=1 MAXOPT=1 SAIFPOWER=0 > synth_${d}_$f.log 2>&1 & )
  done
done
```

- 兩邊的 `WALLY` 必須分開設定：`wrapperGen.py` 用 `$WALLY/src` 找 core 的原始碼。
- 每次約 67 分鐘。結果在 `synthDC/runs/wallypipelinedcore_syn_sram_rv64imc_..._<FREQ>_MHz_..._<git hash>/reports/`。
- 合成的是 `wallypipelinedcore`（core 本身，含 cache 與分支預測器的 SRAM），不含 uncore 與 main memory。

### 4.3 讀結果

```bash
for d in cvw-base cvw; do for f in 450 500 1000; do
  r=$(ls -d ~/ca-project/$d/synthDC/runs/wallypipelinedcore_syn_sram_rv64imc_*_${f}_MHz_* | tail -1)
  echo "=== $d $f MHz"
  grep -E "Combinational area|Noncombinational area|Macro/Black Box area|Total cell area" $r/reports/area.rep
  grep -E "Startpoint|Endpoint|slack" $r/reports/timing.rep | head -3
done; done
```

Fmax = 1000 / (週期 − slack) MHz。slack 為正時，DC 達標後不再繼續加速，算出的是下限。

課程的 `synth.tcl` 在 `MAXOPT=1` 下會 flatten 並 retime，報告只有總面積，暫存器名稱會變成 `clk_r_REG...`。

---

## 5. Code size 與浮點檢查（Spike 版 ELF）

```bash
cd ~/ca-project/repo/tflm
for c in B0 B1 X1 X2; do
  echo "== $c"; riscv64-unknown-elf-size -A bare/build/$c/nn_bare | grep -E "^\.(text|rodata|data|bss) "
done

# 浮點指令數（應為 0）
riscv64-unknown-elf-objdump -d bare/build/X2/nn_bare | grep -cE "\sf(add|sub|mul|div|ld|sd|lw|sw|mv|cvt)\."
```
