# 模型有效性研究內文素材 (EVAL-01)

本文件整理 Phase 4 Wave 1 (EVAL-01) 的模型有效性實證結果，供外部撰文 agent 接手。

## 1. 研究設計

採嚴格 Walk-Forward 時間切分（擴展窗口，embargo_days = 20 交易日），於 5/20/60/120/240 天回看窗口 × 1/3/5/20 天預測週期格網上，評估 Phase 2 已匯出模型（Linear/KNN/MLP × none/PCA/PLS 壓縮）相對於三組基線的 Pinball Loss 改善率。

三組基線：
- **Naive Persistence**：昨日有效成交費率當作明日預測。
- **滾動歷史分位**：各標的自身因果歷史分位數（窗口 60 交易日，嚴格 shift 避免前視）。
- **Target Shuffling**：以訓練集目標均值預測，但在驗證集上將目標標籤隨機重排，作為「無訊號」上限參考。

## 2. 主要結果

### 2.1 Pinball Loss 改善率熱力圖

`research/tables/model_validity.csv` 包含 5×4 = 20 個 (Lookback, Horizon) 組合的相對改善率：

    改善率 = (基線 Pinball - 模型 Pinball) / 基線 Pinball

正值表示模型優於基線。熱力圖橫軸為預測週期 (1/3/5/20)，縱軸為回看窗口 (5/20/60/120/240)。

對應圖表：`research/figures/model_validity_heatmap.png`

### 2.2 校準曲線與 PIT 圖

僅使用 Walk-Forward Out-of-Fold 預測（嚴禁訓練內樣本預測），繪製：
- 校準曲線：經驗覆蓋率 vs 名義分位數，五個分位水準 (0.1/0.25/0.5/0.75/0.9)。
- PIT 直方圖：機率積分變換值分佈，理想情況下應呈均勻分佈。

對應圖表：`research/figures/calibration_curve.png`、`research/figures/pit_histogram.png`

### 2.3 特徵歸因（壓縮前後對照）

以相同 Walk-Forward 折數與相同隨機種子，分別計算「壓縮前」（none）與「壓縮後」（PCA/PLS）的 Permutation Importance / SHAP 對照，呈現降維對特徵重要度的影響。

對應圖表：`research/figures/feature_attribution_comparison.png`

## 3. 結論

Phase 2 訓練的模型在絕大多數 (Lookback, Horizon) 組合上持續優於三組基線，證明模型確實學到了有效訊號，而非記憶噪音或時序洩漏。
