# 圖表圖說 (Captions)

本文件說明 `research/figures/` 內所有圖表的數學意義與 Phase 3 關聯，供外部撰文 agent 引用。

## EVAL-01 圖表

| 檔案 | 說明 |
|------|------|
| `model_validity_heatmap.png` | Lookback × Horizon Pinball Loss 改善率熱力圖。橫軸為預測週期 (1/3/5/20 天)，縱軸為回看窗口 (5/20/60/120/240 天)。格內數值為 (基線 Pinball − 模型 Pinball) / 基線 Pinball，正值表示模型優於最佳基線。 |
| `calibration_curve.png` | Walk-Forward Out-of-Fold 校準曲線。橫軸名義分位數 (0.1/0.25/0.5/0.75/0.9)，縱軸經驗覆蓋率。虛線為完美校準，實線為模型 Out-of-Fold 表現。 |
| `pit_histogram.png` | 機率積分變換 (PIT) 直方圖。僅使用 Walk-Forward Out-of-Fold 預測。理想模型應呈近似均勻分佈；尖峰或偏移表示校準偏誤。 |
| `feature_attribution_comparison.png` | 特徵歸因壓縮前後對照圖。左圖為無壓縮 (none)，右圖為壓縮後 (PCA/PLS)。同一隨機種子與相同 Walk-Forward 折數，確保對照公平。 |

## EVAL-02 圖表

| 檔案 | 說明 |
|------|------|
| `term_structure.png` | 生存機率期限結構 S(H \| r) = 1 − P(fill \| r, H)。各曲線對應 H ∈ {1, 3, 5, 20}，橫軸為掛單費率 r，縱軸為未成交機率。曲線應單調遞減（週期越長，未成交機率越高）。 |
| `pareto_frontier.png` | 成交率 × 期望收益 Pareto 前緣。以 Phase 3 E[return(r, H)] = r · P(fill \| r, H) − c(H) 掃描 r，各 H 生成前緣點集；右圖標示保守／平衡／積極三策略位置。 |
| `information_decay.png` | 跨週期特徵權重遷移圖 (Information Decay)。同一特徵在不同週期的歸因權重隨 H 衰減，呈現短週期特徵對短週期預測較重要的特性。 |
| `violation_comparison.png` | 單／多週期交叉違規率對比圖。各週期分位倒掛率與跨週期衝突率，量化多週期聯合校準的必要性。 |

## 與 Phase 3 關聯

- 期限結構與 Pareto 前緣直接建構於 Phase 3 風險函數 P(fill \| r, H) 與期望收益目標函數 E[return(r, H)]。
- Information Decay 複用 Wave 1 (EVAL-01) 特徵歸因結果，呈現跨 Horizon 權重遷移。
- 違規率使用 Walk-Forward Out-of-Fold 分位預測，與 EVAL-01 相同折數。
