# 跨週期關係研究內文素材 (EVAL-02)

本文件整理 Phase 4 Wave 2 (EVAL-02) 的跨週期關係數學推導與視覺化結果，供外部撰文 agent 接手。

## 1. 生存機率期限結構

從 Phase 3 風險函數 P(fill | r, H) 推導生存機率：

    S(H | r) = 1 - P(fill | r, H)

於 H ∈ {1, 3, 5, 20} 天產生期限結構曲線，並驗證單調遞減性（隨週期延長，未成交機率遞減）。

對應圖表：`research/figures/term_structure.png`

## 2. 成交率 × 期望收益 Pareto 前緣

以 Phase 3 目標函數 E[return(r, H)] = r · P(fill | r, H) - c(H)，其中 c(H) = annual_rate · H / 252 為空置機會成本，於各 H 掃描 r ∈ [0.01%, 20%] 構建 Pareto 前緣，並標示保守／平衡／積極三策略對應前緣上的不同點。

對應圖表：`research/figures/pareto_frontier.png`

## 3. 跨週期特徵權重遷移圖 (Information Decay)

同一特徵在不同 Lookback 窗口對不同 Horizon 的歸因權重隨 H 的衰減趨勢，複用 Wave 1 特徵歸因結果（Walk-Forward Out-of-Fold）。

對應圖表：`research/figures/information_decay.png`

## 4. 單／多週期交叉違規率對比

分位預測於 H₁ ≠ H₂ 時的分位倒掛（quantile crossing）與週期衝突次數，量化多週期聯合校準（Phase 2 MODL-03）的必要性。

對應圖表：`research/figures/violation_comparison.png`

對應數據：`research/tables/cross_horizon.csv`

## 5. 結論

跨週期關係呈現清晰的數學結構：生存機率隨週期單調遞減、Pareto 前緣在各週期上各異、特徵權重隨週期衰減（Information Decay）、且單週期模型存在可量化的跨週期違規，支持多週期聯合建模的必要性。
