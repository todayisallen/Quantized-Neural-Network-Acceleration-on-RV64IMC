# AI 使用說明

本專題使用 Anthropic 的 Claude（對話式 AI 助理）協助開發。專題的方向、設計決策與取捨由本人決定；AI 依照這些決定撰寫程式碼初稿、協助測試與除錯。AI 提出的建議中，本人只採納其中一部分。

所有編譯、模擬、合成與量測都在學校伺服器（NTHUCAD ic21/ic22/ic16）上由本人執行，報告中的數字皆來自實際執行的輸出。

## 本人決定的部分

- 選題、模型（EfficientNet-Lite0）與整體方向
- 兩條自訂指令的功能與語意（期中定義）
- xqmac8 改為不累加版本、累加交由下一條 `add`，以避免暫存器檔的第三個讀取埠
- 依老師建議移除 zero-point hoisting
- 量測範圍的取捨：RTL 只跑代表性 kernel、放棄 RTL end-to-end 模擬、不做 extension
- 決定採納或不採納 AI 提出的建議
- 期中、期末報告與簡報的撰寫

## AI 協助的部分

| 項目 | 內容 |
|---|---|
| 程式碼初稿 | 依本人的決定撰寫：最佳化 kernel、Spike 指令實作、CV-Wally 的 RTL 修改（decoder、MDU、`xqunit.sv`）、合成設定 |
| 測試 | 撰寫測試程式（`t_xqmac8`、`t_xqrq`、`t_xqtest`、`t_mul`、kernel microbenchmark）；以故意改壞 RTL 的方式確認測試有效 |
| 除錯 | 伺服器環境問題（CentOS 7、PATH、HTIF）、模擬卡住、RTL 位寬錯誤、合成 config 沒有 MDU 等問題的排查 |
| 分析協助 | 反組譯、stall 來源、合成報告的判讀 |
| 文件 | `DESIGN.md`、`EXPERIMENTS.md`、`results/` 的初稿，由本人檢查修改 |

## 如何確認 AI 產生的內容

- AI 提供的 RTL 由本人在 VCS 上重跑所有測試（`t_xqmac8` 10,025 筆、`t_xqrq` 10,039 筆、`t_mul` 3,675 筆全數通過）後才採用。
- 所有 kernel 與整個模型的輸出都與 TFLM 參考實作比對，要求位元一致。
- 報告只使用實際量到的數字，不使用推估值。
