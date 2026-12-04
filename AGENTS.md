<!-- GSD:project-start source:PROJECT.md -->

## Project

**股票出借利息計算機**

這是一個結合「台股雙向借券最佳出借利率量化研究」與「本地即時推論操作系統」的雙軌專案。研究端以證交所公開借券成交資料及免費報價 API（融資餘額、股價與波動率）為基礎，運用傳統機器學習（scikit-learn）與博弈論觀點，評估多回看天期與多預測週期的最佳掛單利率與分位校準方法，並產出完整的內文素材與圖表交接包供其他 agent 撰文；系統端 v1 則復用既有 `投資決策平台` 的 UI/UX 與資料接口，讓使用者輸入個股後自動撈取資料並載入已訓練模型，即時產出不同週期與分位策略的推薦出借利率。

**Core Value:** 以可驗證的實證研究（證明模型確實學到有效訊號、並從數學與視覺化釐清跨週期關係）為基礎，在雙向借券市場中為出借人找到「提高成交機率」與「最大化利息收益」的最佳平衡點，並落地為開箱即用的個股即時利率推論系統。

### Constraints

- **Data Scope**: 台股全市場、近 3 年歷史區間；僅依賴證交所公開借券成交資料與免費報價 API（融資餘額、股價波動率） — 確保資料免費可取得，並於研究 Discussion 說明 3 年長度與資料口徑限制
- **Modeling Scope**: 傳統監督式機器學習（scikit-learn：Linear Regression、KNN、MLP 等），評估 5 / 20 / 60 / 120 / 240 天回看窗口與 1 / 3 / 5 / 20 天預測週期，並納入特徵壓縮與多週期分位校準 — 兼顧可解釋性、實證對照與輕量推論
- **Architecture Reuse**: 系統端 v1 復用 `C:\Users\ricky\OneDrive\文件\投資決策平台` 的 UI/UX 風格與資料接口 — 加速開發並維持一致的個人工具操作體驗
- **System v1 Boundary**: 系統端僅載入研究階段訓練好的模型執行即時推論，不含介面端訓練功能 — 避免 v1 過度膨脹
- **Handoff Boundary**: 僅產出整理完備的研究內文素材與圖表交接包，不直接撰寫文章 — 配合外部撰文 agent 與寫作 skill 分工

<!-- GSD:project-end -->

<!-- GSD:stack-start source:STACK.md -->

## Technology Stack

Technology stack not yet documented. Will populate after codebase mapping or first phase.
<!-- GSD:stack-end -->

<!-- GSD:conventions-start source:CONVENTIONS.md -->

## Conventions

Conventions not yet established. Will populate as patterns emerge during development.
<!-- GSD:conventions-end -->

<!-- GSD:architecture-start source:ARCHITECTURE.md -->

## Architecture

Architecture not yet mapped. Follow existing patterns found in the codebase.
<!-- GSD:architecture-end -->

<!-- GSD:skills-start source:skills/ -->

## Project Skills

No project skills found. Add skills to any of: `.claude/skills/`, `.agents/skills/`, `.cursor/skills/`, `.github/skills/`, or `.codex/skills/` with a `SKILL.md` index file.
<!-- GSD:skills-end -->

<!-- GSD:workflow-start source:GSD defaults -->

## GSD Workflow Enforcement

Before using Edit, Write, or other file-changing tools, start work through a GSD command so planning artifacts and execution context stay in sync.

Use these entry points:
- `$gsd-fast` for a trivial task inline, with no subagents and no PLAN.md
- `$gsd-quick` for small fixes, doc updates, and ad-hoc tasks
- `$gsd-debug` for investigation and bug fixing
- `$gsd-execute-phase` for planned phase work

Do not make direct repo edits outside a GSD workflow unless the user explicitly asks to bypass it.
<!-- GSD:workflow-end -->

<!-- GSD:profile-start -->

## Developer Profile

> Profile not yet configured. Run `$gsd-profile-user` to generate your developer profile.
> This section is managed by `generate-claude-profile` -- do not edit manually.
<!-- GSD:profile-end -->
