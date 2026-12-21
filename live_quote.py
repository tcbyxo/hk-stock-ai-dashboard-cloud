"""
live_quote.py - Free HK stock live quote & intraday chart fetcher.
Sources:
  1. Tencent Finance Quote API (qt.gtimg.cn) - Free, no API key, fast HKEX & HSI quotes
  2. Yahoo Finance intraday bars (1m / 5m / 15m / 60m) - Free intraday candles & VWAP
"""
from __future__ import annotations

import html
import re
import time
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://gu.qq.com/",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}
AASTOCKS_HEADERS = {
    "User-Agent": UA["User-Agent"],
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-HK,zh-TW;q=0.9,en;q=0.8",
    "Referer": "https://www.aastocks.com/tc/stocks/quote/quick-quote.aspx",
    "Cache-Control": "no-cache",
}
TIMEOUT = 8

# Major Hong Kong benchmark indices on Tencent Finance
HK_INDICES = {
    "hkHSI": "恒生指數",
    "hkHSTECH": "恒生科技指數",
    "hkHSCEI": "國企指數",
}


def to_hk_code5(ticker: str) -> str | None:
    """Convert '0700.HK' or '2513.HK' -> '00700' or '02513'."""
    t = ticker.strip().upper()
    if t.endswith(".HK"):
        digits = t[:-3]
        if digits.isdigit():
            return f"{int(digits):05d}"
    return None


def to_tencent_hk_code(ticker: str) -> str | None:
    """Convert '0700.HK' or '2513.HK' -> 'hk00700' or 'hk02513' for Tencent API."""
    c5 = to_hk_code5(ticker)
    return f"hk{c5}" if c5 else None


def aastocks_quote_url(ticker: str) -> str | None:
    """Return official AAStocks Traditional Chinese quick-quote page URL for HK stocks."""
    c5 = to_hk_code5(ticker)
    if not c5:
        return None
    return f"https://www.aastocks.com/tc/stocks/quote/quick-quote.aspx?symbol={c5}"


def _parse_num_text(raw: str) -> float:
    """Parse formatted numeric strings like '412.600', '+1.25%', '12.35M', '3.45億'."""
    s = html.unescape(str(raw or "")).strip().replace(",", "").replace("%", "")
    if not s or s in ("-", "--", "N/A"):
        return np.nan
    mult = 1.0
    if s.endswith(("億", "B", "b")):
        mult = 1e8 if s.endswith("億") else 1e9
        s = s[:-1]
    elif s.endswith(("萬", "M", "m")):
        mult = 1e4 if s.endswith("萬") else 1e6
        s = s[:-1]
    elif s.endswith(("K", "k")):
        mult = 1e3
        s = s[:-1]
    m = re.search(r"[+-]?\d+(?:\.\d+)?", s)
    return float(m.group(0)) * mult if m else np.nan


def fetch_aastocks_quote(ticker: str) -> dict[str, Any] | None:
    """
    Fetch HK stock quote from AAStocks public quick-quote page (best-effort HTML parsing).
    Returns None if the page is unavailable, JS-gated, or layout cannot be parsed.
    """
    url = aastocks_quote_url(ticker)
    if not url:
        return None

    try:
        r = requests.get(
            f"{url}&_={int(time.time() * 1000)}",
            headers=AASTOCKS_HEADERS,
            timeout=TIMEOUT,
        )
        if r.status_code != 200 or not r.text:
            return None
        page = r.text
    except Exception:
        return None

    # Strip <script> and <style> blocks first to avoid matching stray JS/CSS numbers
    clean_page = re.sub(r"<(?:script|style)[^>]*>.*?</(?:script|style)>", " ", page, flags=re.S | re.I)

    # Extract last price via common AAStocks quick-quote patterns (supporting nested tags)
    price = np.nan
    for pat in [
        r'id="[^"]*(?:lblLast|labelLast)[^"]*"[^>]*>(?:(?!</(?:span|div)>).)*?([0-9,]+\.\d+)',
        r'class="[^"]*(?:font28|cls_last|last-price)[^"]*"[^>]*>(?:(?!</(?:span|div)>).)*?([0-9,]+\.\d+)',
        r'"last"\s*:\s*"?([0-9,]+\.\d+)"?',
        r'現價[^0-9]{0,120}([0-9,]+\.\d+)',
    ]:
        target_text = page if '"last"' in pat else clean_page
        m = re.search(pat, target_text, re.S | re.I)
        if m:
            cand = _parse_num_text(m.group(1))
            if pd.notna(cand) and cand > 0:
                price = cand
                break

    if np.isnan(price) or price <= 0:
        return None

    def _find_field(patterns: list[str], default: float = np.nan) -> float:
        for pat in patterns:
            m = re.search(pat, page, re.S | re.I)
            if m:
                v = _parse_num_text(m.group(1))
                if pd.notna(v):
                    return v
        return default

    prev_close = _find_field([
        r'前收市價[^0-9]{0,120}([0-9,]+\.\d+)',
        r'昨收[^0-9]{0,120}([0-9,]+\.\d+)',
        r'"prev_close"\s*:\s*"?([0-9,]+\.\d+)"?',
    ], default=price)
    open_p = _find_field([
        r'開市價[^0-9]{0,120}([0-9,]+\.\d+)',
        r'開市[^0-9]{0,120}([0-9,]+\.\d+)',
        r'"open"\s*:\s*"?([0-9,]+\.\d+)"?',
    ], default=price)
    high_p = _find_field([
        r'最高[^0-9]{0,120}([0-9,]+\.\d+)',
        r'"high"\s*:\s*"?([0-9,]+\.\d+)"?',
    ], default=price)
    low_p = _find_field([
        r'最低[^0-9]{0,120}([0-9,]+\.\d+)',
        r'"low"\s*:\s*"?([0-9,]+\.\d+)"?',
    ], default=price)
    vol = _find_field([
        r'成交量[^0-9]{0,120}([0-9,.]+[萬億MKmk]?)',
    ], default=np.nan)
    turnover = _find_field([
        r'成交金額[^0-9]{0,120}([0-9,.]+[萬億MBmb]?)',
        r'成交額[^0-9]{0,120}([0-9,.]+[萬億MBmb]?)',
    ], default=np.nan)

    chg = price - prev_close if (pd.notna(prev_close) and prev_close > 0) else 0.0
    chg_pct = (chg / prev_close * 100.0) if (pd.notna(prev_close) and prev_close > 0) else 0.0

    # Extract Chinese stock name from title tag if available
    name = ticker
    tm = re.search(r"<title[^>]*>(.*?)</title>", page, re.S | re.I)
    if tm:
        t_clean = html.unescape(tm.group(1)).strip()
        nm = re.match(r"([^\(\-\|]+)", t_clean)
        if nm and nm.group(1).strip():
            name = nm.group(1).strip()[:20]

    q_time = ""
    qm = re.search(r"(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}(?::\d{2})?)", page)
    if qm:
        q_time = qm.group(1)

    return {
        "ticker": ticker,
        "name": name,
        "price": price,
        "prev_close": prev_close,
        "open": open_p,
        "high": max(high_p, price),
        "low": min(low_p, price),
        "change": chg,
        "change_pct": chg_pct,
        "volume": vol,
        "turnover": turnover,
        "high_52w": np.nan,
        "low_52w": np.nan,
        "quote_time": q_time or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "fetched_at": datetime.now().strftime("%H:%M:%S"),
        "source": "AAStocks（阿斯達克）",
    }


def _safe_float(val: str, default: float = np.nan) -> float:
    try:
        return float(val) if val not in ("", None) else default
    except (ValueError, TypeError):
        return default


def parse_tencent_quote(raw_line: str) -> dict[str, Any] | None:
    """Parse one line from qt.gtimg.cn response (v_hk00700="100~Name~Code~Price~...")."""
    if '="' not in raw_line:
        return None
    left, right = raw_line.split('="', 1)
    code_key = left.replace("v_", "").strip()
    payload = right.rsplit('"', 1)[0]
    if not payload or "~" not in payload:
        return None

    parts = payload.split("~")
    if len(parts) < 35:
        return None

    price = _safe_float(parts[3])
    prev_close = _safe_float(parts[4])
    open_p = _safe_float(parts[5])
    if np.isnan(price) or price <= 0:
        return None

    chg = _safe_float(parts[31], price - prev_close if pd.notna(prev_close) else 0.0)
    chg_pct = _safe_float(
        parts[32],
        ((price / prev_close - 1) * 100) if (pd.notna(prev_close) and prev_close > 0) else 0.0,
    )
    high_p = _safe_float(parts[33], price)
    low_p = _safe_float(parts[34], price)
    volume = _safe_float(parts[36], _safe_float(parts[6], 0.0))
    turnover = _safe_float(parts[37], 0.0)
    high_52w = _safe_float(parts[48]) if len(parts) > 48 else np.nan
    low_52w = _safe_float(parts[49]) if len(parts) > 49 else np.nan
    quote_time = parts[30].strip() if len(parts) > 30 else ""

    return {
        "code_key": code_key,
        "name": parts[1].strip(),
        "code": parts[2].strip(),
        "price": price,
        "prev_close": prev_close,
        "open": open_p,
        "high": high_p,
        "low": low_p,
        "change": chg,
        "change_pct": chg_pct,
        "volume": volume,
        "turnover": turnover,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "quote_time": quote_time,
        "source": "騰訊財經免費報價",
    }


def fetch_tencent_batch(codes: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch multiple HK stocks or indices in a single fast HTTP call with cache-busting."""
    valid_codes = [c for c in codes if c]
    if not valid_codes:
        return {}
    url = f"https://qt.gtimg.cn/q={','.join(valid_codes)}&_={int(time.time() * 1000)}"
    try:
        r = requests.get(url, headers=UA, timeout=TIMEOUT)
        r.raise_for_status()
        # Tencent returns GBK-encoded text
        text = r.content.decode("gbk", errors="replace")
    except Exception:
        return {}

    result: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        parsed = parse_tencent_quote(line.strip())
        if parsed:
            result[parsed["code_key"]] = parsed
    return result


def fetch_live_quote(ticker: str, preferred_source: str = "auto") -> dict[str, Any]:
    """
    Fetch free HK/US quote with selectable source:
      - 'auto': AAStocks (HK) -> Tencent Finance -> Yahoo Finance
      - 'aastocks': AAStocks first, fallback to Tencent/Yahoo if unavailable
      - 'tencent': Tencent Finance first, fallback to Yahoo
      - 'yahoo': Yahoo Finance directly
    """
    pref = preferred_source.lower().strip()

    # 1. AAStocks (when preferred or auto for HKEX stocks)
    if pref in ("auto", "aastocks") and ticker.upper().endswith(".HK"):
        aa_q = fetch_aastocks_quote(ticker)
        if aa_q:
            return aa_q

    # 2. Tencent Finance
    if pref in ("auto", "aastocks", "tencent"):
        tc = to_tencent_hk_code(ticker)
        if tc:
            batch = fetch_tencent_batch([tc])
            if tc in batch:
                q = batch[tc]
                q["ticker"] = ticker
                q["fetched_at"] = datetime.now().strftime("%H:%M:%S")
                if pref == "aastocks":
                    q["source"] = "騰訊財經（AAStocks 暫未能解析，已自動備援）"
                return q

    # 3. Fallback: Yahoo Finance fast_info / recent 1m bars
    try:
        t_obj = yf.Ticker(ticker)
        hist = t_obj.history(period="2d", interval="1m", auto_adjust=False)
        if hist is not None and not hist.empty:
            last_row = hist.iloc[-1]
            price = float(last_row["Close"])
            open_p = float(hist["Open"].iloc[0])
            high_p = float(hist["High"].max())
            low_p = float(hist["Low"].min())
            vol = float(hist["Volume"].sum())
            fi = getattr(t_obj, "fast_info", None) or {}
            prev_close = float(fi.get("previousClose") or fi.get("regularMarketPreviousClose") or open_p)
            chg = price - prev_close
            chg_pct = (chg / prev_close * 100) if prev_close > 0 else 0.0
            return {
                "ticker": ticker,
                "name": ticker,
                "price": price,
                "prev_close": prev_close,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "change": chg,
                "change_pct": chg_pct,
                "volume": vol,
                "turnover": np.nan,
                "high_52w": np.nan,
                "low_52w": np.nan,
                "quote_time": str(hist.index[-1])[:19],
                "fetched_at": datetime.now().strftime("%H:%M:%S"),
                "source": "Yahoo Finance（備援）",
            }
    except Exception:
        pass

    return {
        "ticker": ticker,
        "error": f"暫未能取得 {ticker} 即時報價，請稍後重試。",
        "fetched_at": datetime.now().strftime("%H:%M:%S"),
    }


def fetch_hk_indices_live() -> list[dict[str, Any]]:
    """Fetch Hang Seng Index, HSTECH, and HSCEI free live quotes."""
    batch = fetch_tencent_batch(list(HK_INDICES.keys()))
    out = []
    for code_key, label in HK_INDICES.items():
        if code_key in batch:
            item = dict(batch[code_key])
            item["display_name"] = label
            out.append(item)
    return out


def fetch_watchlist_live(watchlist: dict[str, str]) -> pd.DataFrame:
    """Batch-fetch live quotes for the entire HK watchlist in one request."""
    code_map: dict[str, tuple[str, str]] = {}
    for ticker, name in watchlist.items():
        tc = to_tencent_hk_code(ticker)
        if tc:
            code_map[tc] = (ticker, name)

    batch = fetch_tencent_batch(list(code_map.keys()))
    rows = []
    for tc, (ticker, name) in code_map.items():
        q = batch.get(tc)
        if not q:
            continue
        rng = max(q["high"] - q["low"], 1e-9)
        pos_in_day = (q["price"] - q["low"]) / rng * 100
        rows.append({
            "代號": ticker,
            "名稱": name,
            "現價": round(q["price"], 3),
            "升跌額": round(q["change"], 3),
            "升跌幅(%)": round(q["change_pct"], 2),
            "今開": round(q["open"], 3),
            "最高": round(q["high"], 3),
            "最低": round(q["low"], 3),
            "日內位置(%)": round(pos_in_day, 1),
            "成交量": int(q["volume"]) if pd.notna(q["volume"]) else 0,
            "報價時間": q["quote_time"],
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("升跌幅(%)", ascending=False).reset_index(drop=True)


def fetch_intraday_bars(ticker: str, interval: str = "5m") -> pd.DataFrame:
    """
    Fetch free intraday OHLCV bars from Yahoo Finance and compute VWAP, EMA9, EMA21.
    Note: Yahoo Finance HKEX intraday data may be ~15-min delayed.
    """
    period_map = {"1m": "1d", "5m": "5d", "15m": "5d", "60m": "1mo"}
    period = period_map.get(interval, "5d")
    try:
        df = yf.download(
            ticker, period=period, interval=interval, auto_adjust=False, progress=False
        )
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        if df.empty:
            return pd.DataFrame()
    except Exception:
        return pd.DataFrame()

    # Convert timestamps to Hong Kong time
    if df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Hong_Kong")
    else:
        df.index = df.index.tz_localize("UTC").tz_convert("Asia/Hong_Kong")

    # Keep only the latest trading day for 1m/5m, or last 2-3 days for 15m/60m
    if interval in ("1m", "5m"):
        latest_day = df.index[-1].date()
        day_df = df[df.index.date == latest_day].copy()
        if len(day_df) >= 3:
            df = day_df

    # Compute session VWAP (resets per trading date)
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].fillna(0.0)
    dates = df.index.date
    cum_pv = (typical * vol).groupby(dates).cumsum()
    cum_v = vol.groupby(dates).cumsum().replace(0, np.nan)
    df["VWAP"] = cum_pv / cum_v
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()

    return df


def analyze_intraday_bias(df: pd.DataFrame, quote: dict[str, Any]) -> dict[str, Any]:
    """Summarize intraday momentum using VWAP, EMA9/21, and day-range position."""
    if df.empty:
        return {
            "bias": "休市或暫無分時數據",
            "tone": "info",
            "summary": "目前未能取得即市分時 K 線（可能屬非交易時段或新股分時數據未更新）。",
        }

    last = df.iloc[-1]
    c = float(last["Close"])
    vwap = float(last["VWAP"]) if pd.notna(last.get("VWAP")) else c
    ema9 = float(last["EMA9"]) if pd.notna(last.get("EMA9")) else c
    ema21 = float(last["EMA21"]) if pd.notna(last.get("EMA21")) else c

    # Opening range (first 3 bars of latest session)
    latest_day = df.index[-1].date()
    day_bars = df[df.index.date == latest_day]
    orb_high = float(day_bars["High"].iloc[:3].max()) if len(day_bars) >= 3 else float(day_bars["High"].max())
    orb_low = float(day_bars["Low"].iloc[:3].min()) if len(day_bars) >= 3 else float(day_bars["Low"].min())

    score = 0
    reasons: list[str] = []

    if c > vwap:
        score += 2
        reasons.append(f"現價企於即市均價線 VWAP（{vwap:.3f}）之上，即市買盤佔優")
    else:
        score -= 2
        reasons.append(f"現價受壓於即市均價線 VWAP（{vwap:.3f}）之下，即市沽壓較重")

    if ema9 > ema21:
        score += 1
        reasons.append("分時短均線呈多頭排列（EMA9 > EMA21）")
    else:
        score -= 1
        reasons.append("分時短均線呈空頭排列（EMA9 < EMA21）")

    if c > orb_high:
        score += 1
        reasons.append(f"已突破開市初期高位（{orb_high:.3f}）")
    elif c < orb_low:
        score -= 1
        reasons.append(f"已跌穿開市初期低位（{orb_low:.3f}）")

    if score >= 3:
        bias, tone = "即市趨向偏強（買盤主導）", "success"
    elif score <= -3:
        bias, tone = "即市趨向偏弱（沽壓主導）", "error"
    else:
        bias, tone = "即市區間拉鋸（上落整固）", "info"

    return {
        "bias": bias,
        "tone": tone,
        "vwap": vwap,
        "orb_high": orb_high,
        "orb_low": orb_low,
        "summary": "；".join(reasons) + "。",
    }
