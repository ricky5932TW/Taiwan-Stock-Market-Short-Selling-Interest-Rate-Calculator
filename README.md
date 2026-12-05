# 股票出借利息計算機 (`sbl-calc`)

台股雙向借券最佳出借利率量化研究與本地即時推論系統。

## 快速開始（從 GitHub Clone 後直接執行）

本專案使用 [`uv`](https://docs.astral.sh/uv/) 與 `pyproject.toml` + `uv.lock` 鎖定完整 Python 3.12 虛擬環境。

```powershell
git clone <your-repo-url>
cd 股票出借利息計算機
uv sync
```

執行指令時直接使用 `uv run`（無須手動啟用 `.venv`）：

```powershell
uv run pytest
uv run python -c "import sbl_calc; print(sbl_calc.__version__)"
```
