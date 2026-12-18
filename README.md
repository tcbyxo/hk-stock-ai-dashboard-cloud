# 港股陰陽燭與 AI 走勢分析 Dashboard（雲端版）

本版本專為 **100% 免費雲端部署** 設計，與本機版完全獨立：

- **互動網頁儀表板**：部署於 **Streamlit Community Cloud**（入口檔案：`app.py`），手機與電腦瀏覽器隨時可看。
- **雲端 24 小時定時分析**：由 **GitHub Actions**（`.github/workflows/daily_hk_stock.yml`）於每個港股交易日 **09:00、12:30、16:30（香港時間）** 自動執行 `cloud_report.py`，更新：
  - `reports/latest_report.json`（結構化數據，供 Antigravity Automation 每日讀取）
  - `reports/latest_summary.md`（香港繁體中文摘要報告）
- **自選股清單**：編輯 `my_watchlist.json` 並推送到 GitHub 即可更新雲端追蹤名單。

> 本軟件僅作數據研究及教學用途，不構成任何投資建議。
