# 方法論說明

本文件說明 Phase 4 評估與視覺化管線的完整方法論，涵蓋數據管線、Walk-Forward 切分、模型訓練（Phase 2）、風險函數與期望收益（Phase 3）、以及評估指標。

## 1. 數據管線 (Phase 1)

- **資料來源**：證交所公開借券成交資料（TWSE rwd/zh/lending/t13sa710）與免費報價 API（融資餘額、股價、波動率）。
- **區間**：台股全市場，近 3 年（2021-12-06 至 2025-11-28），共 40 個標的、38,640 筆因果觀察。
- **特徵**：5/20/60/120/240 天回看窗口的 SBL、價格／波動率、保證金特徵；嚴格因果（≤ t），不使用未來資訊。
- **目標**：1/3/5/20 天預測週期的最佳成交費率 (target_max_rate_H) 與成交指示 (target_has_fill_H)。
- **品質門檻**：無未來資訊洩漏稽核、離群值非破壞性標記、原始資料 100% 快取可追溯。

## 2. Walk-Forward 切分與 Embargo Gap (Phase 1 D-09)

- **模式**：擴展窗口（Expanding Window），初始訓練 252 交易日，每折驗證 60 交易日，步進 60 交易日。
- **Embargo Gap**：embargo_days = 20 交易日，嚴格隔離訓練結束與驗證開始，防止時序洩漏。
- **折數**：11 組 Walk-Forward 折（fold 0–10），涵蓋 2022-12 至 2025-10。
- **切分索引**：`data/processed/walk_forward_splits.json`，Phase 4 直接復用。

## 3. 模型訓練 (Phase 2)

- **模型**：Linear Regression、KNeighborsRegressor、MLPRegressor（scikit-learn 傳統監督式學習）。
- **特徵壓縮**：none / PCA / PLS，壓縮器僅於訓練折 fit（零洩漏）。
- **評估指標**：R²、MAE、中位數 Pinball Loss (q=0.5)。
- **多週期聯合校準**：QuantileRegressorEnsemble (5 分位水準)，single/joint/none 校準模式，分位倒掛率 0.0（單調修復）。
- **模型匯出**：20 個 (Lookback, Horizon) cell 的最佳模型 bundle (`data/processed/phase2_model_bundle.joblib`)，含 feature_columns、train medians、scaler，供 Phase 4 推論驗證與 Phase 5 即時推論。

## 4. 風險函數與期望收益 (Phase 3)

- **Hazard Rate 模型**：P(fill | r, H)，per-horizon LogisticRegression，isotonic regression 累積最大投影強制跨週期單調性。
- **期望收益**：E[return(r, H)] = r · P(fill | r, H) - c(H)，c(H) = annual_rate · H / 252。
- **最佳化**：golden section + grid search over r ∈ [0.01%, 20%]，輸出保守／平衡／積極分位策略。
- **Walk-Forward 回測**：博弈最佳化策略 vs 歷史均價 vs 固定分位基線，H ∈ {1, 3, 5, 20}。

## 5. 評估指標 (Phase 4)

- **Pinball Loss**：L_q(y, ŷ) = mean(max(q·(y-ŷ), (q-1)·(y-ŷ)))，q ∈ {0.1, 0.25, 0.5, 0.75, 0.9}。
- **改善率**：(基線 Pinball - 模型 Pinball) / 基線 Pinball，正值表示模型優於基線。
- **校準**：經驗覆蓋率 vs 名義分位數，平均校準誤差 |coverage - q|。
- **PIT**：機率積分變換直方圖，理想為均勻分佈。
- **特徵歸因**：Permutation Importance / SHAP 代理，壓縮前後對照。
- **跨週期違規**：分位倒掛率與跨週期衝突率，量化單／多週期模型一致性。

所有評估僅使用 Walk-Forward Out-of-Fold 預測，禁止訓練內樣本預測進入校準與 PIT。
