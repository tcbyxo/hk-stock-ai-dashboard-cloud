"""
cloud_report.py - Headless scheduled HK stock analysis generator for GitHub Actions.
Reuses live_quote.py, tech_analysis.py, news_fetcher.py, and walkforward.py without
requiring Streamlit runtime, writing reports/latest_report.json and reports/latest_summary.md.

Research and educational tool only. Not investment advice.
"""
from __future__ import annotations

import html
import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.metrics import accuracy_score

from live_quote import fetch_hk_indices_live, fetch_live_quote
from news_fetcher import get_news
from tech_analysis import (
    add_full_indicators,
    analyze_relative_strength,
    analyze_trend_outlook,
    analyze_weekly_timeframe,
    classify_candles,
    find_key_yin_yang_levels,
)
from walkforward import FEATURES_LOCAL as FEATURES, make_model
from watchlist_store import load_my_watchlist

HK_TZ = timezone(timedelta(hours=8))
BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"


def _safe_float(val: Any, digits: int = 4) -> float | None:
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def _load_daily_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(how="all")
    if df.empty:
        t_obj = yf.Ticker(ticker)
        df = t_obj.history(period=period, interval="1d", auto_adjust=True)
        if df.empty and period != "max":
            df = t_obj.history(period="max", interval="1d", auto_adjust=True)
        df = df.dropna(how="all")
    if df.empty:
        raise ValueError(f"No historical OHLCV data available for {ticker}")
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(
        subset=["Open", "High", "Low", "Close"]
    )


def _load_hsi_daily() -> pd.DataFrame | None:
    try:
        hsi = yf.download("^HSI", period="6mo", interval="1d", auto_adjust=True, progress=False)
        if isinstance(hsi.columns, pd.MultiIndex):
            hsi.columns = hsi.columns.get_level_values(0)
        hsi = hsi.dropna(how="all")
        return hsi[["Close"]] if not hsi.empty else None
    except Exception:
        return None


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    f, c = pd.DataFrame(index=df.index), df["Close"]
    f["ret_1"], f["ret_2"] = c.pct_change(1), c.pct_change(2)
    f["ret_5"], f["ret_20"] = c.pct_change(5), c.pct_change(20)
    f["vol_10"] = c.pct_change().rolling(10).std()
    f["vol_20"] = c.pct_change().rolling(20).std()
    f["ma_5_20"] = df["MA5"] / df["MA20"] - 1
    f["ma_20_60"] = df["MA20"] / df["MA60"] - 1
    f["ma_20_bias"] = c / df["MA20"] - 1
    f["rsi_14"] = df["RSI14"] / 100
    f["macd_hist"] = df["MACD_hist"] / c
    f["bb_pctb"] = df["BB_pctb"]
    mv, sv = df["Volume"].rolling(20).mean(), df["Volume"].rolling(20).std()
    f["vol_z"] = (df["Volume"] - mv) / sv
    f["hl_range"] = (df["High"] - df["Low"]) / c
    return f


def _run_ml_1d(df: pd.DataFrame) -> tuple[float | None, float | None, int]:
    """Fit a quick Logistic Regression 1-day-ahead model if enough samples exist."""
    feat = _build_features(df)
    fwd = df["Close"].shift(-1) / df["Close"] - 1
    data = feat.copy()
    data["fwd_ret"] = fwd
    data["y"] = np.where(fwd.notna(), (fwd > 0).astype(float), np.nan)
    data = data.dropna(subset=FEATURES + ["fwd_ret", "y"])
    if len(data) < 40:
        return None, None, len(data)

    min_test = 40 if len(data) >= 150 else max(10, int(len(data) * 0.2))
    n_test = max(int(len(data) * 0.25), min_test)
    tr, te = data.iloc[:-n_test], data.iloc[-n_test:]
    if len(tr) < 25 or len(te) < 5:
        return None, None, len(data)

    model = make_model("Logistic Regression")
    model.fit(tr[FEATURES], tr["y"].astype(int))
    te_prob = model.predict_proba(te[FEATURES])[:, 1]
    te_pred = (te_prob > 0.5).astype(int)
    oos_acc = float(accuracy_score(te["y"].astype(int).values, te_pred))

    latest_feat = feat.dropna(subset=FEATURES)
    if latest_feat.empty:
        return None, oos_acc, len(data)
    p_up = float(model.predict_proba(latest_feat.iloc[[-1]][FEATURES])[0, 1])
    return p_up, oos_acc, len(data)


def analyze_single_stock(ticker: str, name: str, hsi_df: pd.DataFrame | None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "ticker": ticker,
        "name": name,
        "status": "ok",
    }

    # 1. Live quote (best-effort)
    try:
        q = fetch_live_quote(ticker)
        if q and not q.get("error"):
            entry["live_quote"] = {
                "price": _safe_float(q.get("price"), 3),
                "change": _safe_float(q.get("change"), 3),
                "change_pct": _safe_float(q.get("change_pct"), 2),
                "open": _safe_float(q.get("open"), 3),
                "high": _safe_float(q.get("high"), 3),
                "low": _safe_float(q.get("low"), 3),
                "prev_close": _safe_float(q.get("prev_close"), 3),
                "volume": _safe_float(q.get("volume"), 0),
                "quote_time": str(q.get("quote_time") or ""),
                "source": str(q.get("source") or ""),
            }
    except Exception as exc:
        entry["live_quote_error"] = str(exc)

    # 2. Historical OHLCV + Technical Analysis + ML
    try:
        raw = _load_daily_history(ticker, period="2y")
        df = add_full_indicators(raw)
        p_up, oos_acc, ml_samples = _run_ml_1d(df)

        candles = classify_candles(df)
        levels = find_key_yin_yang_levels(df, candles, lookback=min(60, len(df)))
        weekly_info = analyze_weekly_timeframe(df)
        rel_hsi = analyze_relative_strength(df, hsi_df)
        outlook = analyze_trend_outlook(
            df, candles, levels, p_up, weekly=weekly_info, rel_hsi=rel_hsi
        )

        last_row = df.iloc[-1]
        last_close = float(last_row["Close"])
        chg_1d = float(df["Close"].pct_change().iloc[-1]) if len(df) > 1 else 0.0
        chg_5d = float(df["Close"].pct_change(5).iloc[-1]) if len(df) > 5 else None

        entry["daily_summary"] = {
            "last_bar_date": str(df.index[-1])[:10],
            "close": _safe_float(last_close, 3),
            "change_1d_pct": _safe_float(chg_1d * 100, 2),
            "change_5d_pct": _safe_float(chg_5d * 100, 2) if chg_5d is not None else None,
            "rsi14": _safe_float(last_row.get("RSI14"), 1),
            "ma5": _safe_float(last_row.get("MA5"), 3),
            "ma20": _safe_float(last_row.get("MA20"), 3),
            "ma60": _safe_float(last_row.get("MA60"), 3),
        }
        latest_c = outlook.get("latest_candle")
        latest_candle_type = (
            str(latest_c["candle_type"])
            if latest_c is not None and "candle_type" in latest_c
            else ""
        )
        entry["technical_outlook"] = {
            "direction": outlook.get("direction", ""),
            "score": int(outlook.get("score", 0)),
            "resonance": outlook.get("resonance_label", ""),
            "weekly_candle": weekly_info.get("weekly_candle", ""),
            "latest_candle": latest_candle_type,
            "streak": levels.get("streak_label", ""),
            "nearest_support": _safe_float(levels.get("nearest_support"), 3),
            "nearest_resistance": _safe_float(levels.get("nearest_resistance"), 3),
            "summary": outlook.get("summary", ""),
        }
        entry["ml_1d"] = {
            "up_probability_pct": _safe_float(p_up * 100, 1) if p_up is not None else None,
            "oos_accuracy_pct": _safe_float(oos_acc * 100, 1) if oos_acc is not None else None,
            "samples": ml_samples,
        }
    except Exception as exc:
        entry["status"] = "partial_error"
        entry["analysis_error"] = str(exc)

    # 3. Latest headlines (best-effort)
    try:
        news_df = get_news(ticker, name, use_av=False, use_hkex=True)
        headlines = []
        if news_df is not None and not news_df.empty:
            for _, row in news_df.head(5).iterrows():
                headlines.append(
                    {
                        "title": str(row.get("標題") or row.get("title") or ""),
                        "source": str(row.get("來源") or row.get("source") or ""),
                        "published": str(row.get("時間") or row.get("published") or ""),
                    }
                )
        entry["news"] = headlines
    except Exception as exc:
        entry["news"] = []
        entry["news_error"] = str(exc)

    return entry


def build_markdown_summary(report: dict[str, Any]) -> str:
    lines = [
        "# 港股雲端定時分析報告",
        "",
        f"- **更新時間（香港時間）**：`{report['generated_at_hkt']}`",
        "- **備註**：研究及資訊參考用途，不構成任何投資建議。",
        "",
    ]

    indices = report.get("hk_indices") or []
    if indices:
        lines.append("## 大市主要指數")
        lines.append("")
        lines.append("| 指數 | 現價 | 漲跌 | 漲跌幅 |")
        lines.append("| :--- | ---: | ---: | ---: |")
        for idx in indices:
            lines.append(
                f"| {idx['name']} | {idx['price']} | {idx['change']:+.2f} | {idx['change_pct']:+.2f}% |"
            )
        lines.append("")

    lines.append("## 自選股總覽")
    lines.append("")
    lines.append("| 代號 | 名稱 | 現價／收市 | 單日變動 | 技術趨向 | 評分 | ML 明日升機率 | 支撐 / 阻力 |")
    lines.append("| :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |")

    for s in report.get("stocks", []):
        lq = s.get("live_quote") or {}
        ds = s.get("daily_summary") or {}
        to = s.get("technical_outlook") or {}
        ml = s.get("ml_1d") or {}

        price = lq.get("price") if lq.get("price") is not None else ds.get("close")
        chg = lq.get("change_pct") if lq.get("change_pct") is not None else ds.get("change_1d_pct")
        price_str = f"{price:.3f}" if isinstance(price, (int, float)) else "N/A"
        chg_str = f"{chg:+.2f}%" if isinstance(chg, (int, float)) else "N/A"
        direction = (to.get("direction") or "N/A").split("（")[0]
        score = to.get("score")
        score_str = f"{score:+d}" if isinstance(score, int) else "N/A"
        ml_p = ml.get("up_probability_pct")
        ml_str = f"{ml_p:.1f}%" if isinstance(ml_p, (int, float)) else "樣本不足"
        sup = to.get("nearest_support")
        res = to.get("nearest_resistance")
        sr_str = f"{sup if sup is not None else '-'} / {res if res is not None else '-'}"
        lines.append(
            f"| `{s['ticker']}` | {s['name']} | {price_str} | {chg_str} | {direction} | {score_str} | {ml_str} | {sr_str} |"
        )

    lines.append("")
    lines.append("## 個股重點與最新新聞")
    lines.append("")
    for s in report.get("stocks", []):
        to = s.get("technical_outlook") or {}
        lines.append(f"### {s['ticker']} — {s['name']}")
        if to.get("summary"):
            lines.append(f"- **走勢總結**：{to['summary']}")
        if to.get("latest_candle"):
            lines.append(f"- **最新陰陽燭**：{to['latest_candle']}（{to.get('streak', '')}）｜週線：{to.get('weekly_candle', '')}")
        news_items = s.get("news") or []
        if news_items:
            lines.append("- **最新相關新聞／公告**：")
            for n in news_items[:3]:
                if n.get("title"):
                    lines.append(f"  - [{n.get('source', '')}] {n['title']}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def build_telegram_html(report: dict[str, Any]) -> str:
    """Format a concise, mobile-friendly Hong Kong Traditional Chinese Telegram HTML brief."""
    esc = html.escape
    lines = [
        "<b>📈 港股雲端定時簡報</b>",
        f"🕒 <code>{esc(report['generated_at_hkt'])}</code>",
        "",
    ]

    indices = report.get("hk_indices") or []
    if indices:
        lines.append("<b>🌐 大市主要指數</b>")
        for idx in indices:
            chg_pct = idx.get("change_pct", 0.0)
            arrow = "🔴" if chg_pct > 0 else ("🟢" if chg_pct < 0 else "⚪")
            lines.append(
                f"{arrow} {esc(idx['name'])}：<b>{idx['price']:,.2f}</b> ({chg_pct:+.2f}%)"
            )
        lines.append("")

    lines.append("<b>⭐ 自選股重點</b>")
    for s in report.get("stocks", []):
        lq = s.get("live_quote") or {}
        ds = s.get("daily_summary") or {}
        to = s.get("technical_outlook") or {}
        ml = s.get("ml_1d") or {}

        price = lq.get("price") if lq.get("price") is not None else ds.get("close")
        chg = lq.get("change_pct") if lq.get("change_pct") is not None else ds.get("change_1d_pct")
        price_str = f"{price:.3f}" if isinstance(price, (int, float)) else "N/A"
        chg_str = f"{chg:+.2f}%" if isinstance(chg, (int, float)) else "N/A"
        direction = (to.get("direction") or "N/A").split("（")[0]
        score = to.get("score")
        score_str = f"{score:+d}" if isinstance(score, int) else "N/A"
        ml_p = ml.get("up_probability_pct")
        ml_str = f"{ml_p:.1f}%" if isinstance(ml_p, (int, float)) else "樣本不足"
        candle = to.get("latest_candle") or "-"
        streak = to.get("streak") or ""
        candle_str = f"{candle}（{streak}）" if streak else candle

        lines.append(
            f"• <b>{esc(s['ticker'])} {esc(s['name'])}</b>：<code>{price_str}</code> ({chg_str})"
        )
        lines.append(
            f"  趨向：{esc(direction)} (評分 {score_str})｜ML 升機率：{ml_str}"
        )
        lines.append(f"  陰陽燭：{esc(candle_str)}")

        news_items = s.get("news") or []
        if news_items and news_items[0].get("title"):
            top_news = news_items[0]["title"]
            if len(top_news) > 70:
                top_news = top_news[:67] + "..."
            lines.append(f"  📰 {esc(top_news)}")
        lines.append("")

    dashboard_url = os.getenv("DASHBOARD_URL", "").strip()
    if dashboard_url:
        lines.append(f"🔗 <a href=\"{esc(dashboard_url)}\">打開雲端互動儀表板</a>")
    lines.append(
        "📄 <a href=\"https://github.com/tcbyxo/hk-stock-ai-dashboard-cloud/blob/main/reports/latest_summary.md\">檢視完整 Markdown 報告</a>"
    )
    lines.append("<i>* 僅作數據研究用途，非投資建議</i>")
    return "\n".join(lines).strip()


def send_telegram_notification(report: dict[str, Any]) -> None:
    """Send report summary via Telegram Bot API if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("Telegram push skipped (TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not configured).")
        return

    text = build_telegram_html(report)
    # Split into chunks <= 4000 chars on line boundaries if needed
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.splitlines():
        if cur and cur_len + len(line) + 1 > 4000:
            chunks.append("\n".join(cur))
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += len(line) + 1
    if cur:
        chunks.append("\n".join(cur))

    api_url = f"https://api.telegram.org/bot{token}/sendMessage"
    for idx, chunk in enumerate(chunks, start=1):
        resp = requests.post(
            api_url,
            json={
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        if not resp.ok:
            raise RuntimeError(f"Telegram API error (part {idx}/{len(chunks)}): {resp.status_code} {resp.text[:300]}")
    print(f"Telegram notification sent successfully ({len(chunks)} message(s)).")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    now_hkt = datetime.now(HK_TZ)

    # Fetch HK indices
    indices_clean = []
    try:
        for item in fetch_hk_indices_live() or []:
            indices_clean.append(
                {
                    "name": item.get("display_name", ""),
                    "price": _safe_float(item.get("price"), 2),
                    "change": _safe_float(item.get("change"), 2) or 0.0,
                    "change_pct": _safe_float(item.get("change_pct"), 2) or 0.0,
                }
            )
    except Exception:
        pass

    hsi_df = _load_hsi_daily()
    watchlist = load_my_watchlist()
    stocks_results = [
        analyze_single_stock(ticker, name, hsi_df)
        for ticker, name in watchlist.items()
    ]

    report = {
        "generated_at_hkt": now_hkt.strftime("%Y-%m-%d %H:%M:%S (UTC+8)"),
        "generated_at_iso": now_hkt.isoformat(),
        "hk_indices": indices_clean,
        "stocks": stocks_results,
    }

    json_path = REPORTS_DIR / "latest_report.json"
    md_path = REPORTS_DIR / "latest_summary.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(build_markdown_summary(report), encoding="utf-8")
    print(f"Cloud report generated successfully: {len(stocks_results)} stocks -> {json_path}")

    send_telegram_notification(report)


if __name__ == "__main__":
    main()
