"""
news_fetcher.py — 港股新聞 / 公告抓取（喺本地執行時联网）

來源：
  1. Yahoo Finance News        — 無需 key，港股英文來源偏薄
  2. Google News RSS (zh-HK)   — 無需 key，中文覆蓋較好
  3. Alpha Vantage              — 需免費 key，有官方 sentiment 分數
  4. HKEX 披露易                — best-effort，endpoint 未驗證，可能需更新
  5. 自訂 RSS                   — 喺下面 RSS_SOURCES 加

情感分析：
  - Alpha Vantage 有官方分數（可選）
  - 其他用極簡詞典法，準確度低，只作方向參考
"""
from __future__ import annotations

import html
import os
import re
from email.utils import parsedate_to_datetime

import pandas as pd
import requests
import yfinance as yf

UA = {"User-Agent": "Mozilla/5.0 (compatible; HKDash/1.0)"}
TIMEOUT = 15

# ---------- 可自訂 RSS 來源（格式：名称 -> 模板，{q} 會替換成查詢詞）----------
RSS_SOURCES: dict[str, str] = {
    "Google News HK": "https://news.google.com/rss/search?q={q}&hl=zh-HK&gl=HK&ceid=HK:zh-Hant",
    # 以下需要你自己確認 URL 是否有效後取消註解：
    # "經濟日報":   "https://news.rthk.hk/rss/xxx.xml",
    # "AAStocks":   "https://www.aastocks.com/...",
    # "HKET":       "https://news.hket.com/rss/...",
}

# HKEX 披露易（未驗證 — 用 verify_sources.py 測試，唔通就換 endpoint）
HKEX_ENDPOINT = "https://www1.hkexnews.hk/search/titlesearch.xhtml"
HKEX_PARAMS = {
    "lang": "ZH", "category": "0", "market": "SEHK",
    "stockId": "", "searchType": "1", "documentType": "-1",
    "t1date": "", "t2date": "", "sortDir": "0", "rowRange": "30",
}

AV_URL = "https://www.alphavantage.co/query"

POS_WORDS = ["升", "涨", "好", "good", "beat", "profit", "growth", "upgrade",
             "record", "勝", "復甦", "訂單", "盈利", "超預期", "回購", "派息",
             "上調", "目標價升", "突破"]
NEG_WORDS = ["跌", "挫", "bad", "miss", "loss", "downgrade", "risk", "罰",
             "虧", "裁員", "warn", "低於", "失望", "停牌", "清盤", "減價",
             "下調", "削盈", "違約", "調查"]


# ---------- 工具 ----------
def _tag(block: str, name: str) -> str:
    m = re.search(rf"<{name}[^>]*>(.*?)</{name}>", block, re.S)
    if not m:
        return ""
    v = m.group(1).strip()
    if v.startswith("<![CDATA["):
        v = v[9:]
    if v.endswith("]]>"):
        v = v[:-3]
    return html.unescape(v).strip()


def _to_ts(s: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(parsedate_to_datetime(s))
    except Exception:
        return pd.Timestamp.now(tz="UTC")


def _get(url: str, **kw) -> requests.Response | None:
    try:
        r = requests.get(url, headers=UA, timeout=TIMEOUT, **kw)
        r.raise_for_status()
        return r
    except Exception:
        return None


def sentiment(text: str) -> float:
    """-1 ~ +1。詞典法，非常粗糙。"""
    t = str(text).lower()
    pos = sum(t.count(w.lower()) for w in POS_WORDS)
    neg = sum(t.count(w.lower()) for w in NEG_WORDS)
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


# ---------- 各來源 ----------
def yahoo_news(ticker: str, limit: int = 10) -> list[dict]:
    try:
        raw = yf.Ticker(ticker).news or []
    except Exception:
        return []
    out = []
    for it in raw[:limit]:
        # Support both legacy yfinance schema and newer nested 'content' schema
        content = it.get("content") if isinstance(it.get("content"), dict) else it
        title = content.get("title") or it.get("title")
        if not title:
            continue
        pub_time = content.get("pubDate") or it.get("providerPublishTime")
        try:
            if isinstance(pub_time, (int, float)):
                dt = pd.Timestamp(pub_time, unit="s", tz="UTC").tz_convert("Asia/Hong_Kong")
            elif isinstance(pub_time, str) and pub_time:
                dt = pd.Timestamp(pub_time)
                if dt.tzinfo is None:
                    dt = dt.tz_localize("UTC")
                dt = dt.tz_convert("Asia/Hong_Kong")
            else:
                dt = pd.Timestamp.now(tz="Asia/Hong_Kong")
        except Exception:
            dt = pd.Timestamp.now(tz="Asia/Hong_Kong")
        provider = content.get("provider")
        source_name = (
            provider.get("displayName") if isinstance(provider, dict) else None
        ) or it.get("publisher") or "Yahoo"
        out.append({"date": dt, "title": title,
                    "source": source_name,
                    "av_sentiment": None})
    return out


def rss_news(template: str, query: str, limit: int = 10, label: str = "") -> list[dict]:
    r = _get(template.format(q=requests.utils.quote(query)))
    if r is None:
        return []
    out = []
    for block in re.findall(r"<item>(.*?)</item>", r.text, re.S)[:limit]:
        title = _tag(block, "title")
        if title:
            out.append({"date": _to_ts(_tag(block, "pubDate")), "title": title,
                        "source": label or "RSS", "av_sentiment": None})
    return out


def alphavantage_news(symbol_code: str, limit: int = 10) -> list[dict]:
    """需 Alpha Vantage 免費 key。HK 覆蓋有限，美股/全球較好。"""
    key = os.getenv("ALPHA_VANTAGE_KEY", "")
    if not key:
        return []
    r = _get(AV_URL, params={"function": "NEWS_SENTIMENT",
                             "tickers": symbol_code, "limit": limit,
                             "apikey": key})
    if r is None:
        return []
    feed = (r.json() or {}).get("feed") or []
    out = []
    for it in feed[:limit]:
        title = it.get("title")
        if not title:
            continue
        raw_t = str(it.get("time_published", ""))
        try:
            dt = pd.Timestamp.strptime(raw_t[:15], "%Y%m%dT%H%M%S").tz_localize("UTC").tz_convert("Asia/Hong_Kong")
        except Exception:
            dt = pd.Timestamp.now(tz="Asia/Hong_Kong")
        try:
            sc = float(it.get("ticker_sentiment", [{}])[0].get("ticker_sentiment_score"))
        except Exception:
            sc = None
        out.append({"date": dt, "title": title,
                    "source": it.get("source", "AlphaVantage"),
                    "av_sentiment": sc})
    return out


def hkex_announcements(code: str, limit: int = 10) -> list[dict]:
    """
    ⚠️ best-effort。HKEX 沒有穩定公開 JSON API，此函數試 grab HTML list。
    如果 verify_sources.py 報告 0 筆，請自行更新 endpoint 或改用其他來源。
    """
    params = dict(HKEX_PARAMS)
    params["stockId"] = ""          # 全市場；過濾留在下方做
    r = _get(HKEX_ENDPOINT, params=params)
    if r is None:
        return []

    out = []
    # 攞標題 + 日期嘅粗略 pattern
    for m in re.finditer(
        r'<a[^>]+href="([^"]+)"[^>]*>([^<]{6,200})</a>', r.text
    ):
        href, title = m.group(1), html.unescape(m.group(2)).strip()
        if not title or title.lower() in ("more", "search"):
            continue
        if code and code not in href and code not in title:
            continue
        out.append({"date": pd.Timestamp.now(tz="Asia/Hong_Kong"), "title": title[:160],
                    "source": "HKEX", "av_sentiment": None,
                    "url": href if href.startswith("http") else ""})
        if len(out) >= limit:
            break
    return out


# ---------- 聚合 ----------
def get_news(ticker: str, name: str, limit: int = 15,
             use_av: bool = False, use_hkex: bool = True) -> pd.DataFrame:
    code = ticker.replace(".HK", "").lstrip("0") or "0"
    queries = [
        f"{name} {ticker} 股價",
        f"{name} 業績 OR 公告 OR 回購",
        f"{code}.HK HKEX",
    ]

    rows = list(yahoo_news(ticker, limit))

    for label, tpl in RSS_SOURCES.items():
        rows += rss_news(tpl, queries[0], limit, label)

    if use_av:
        rows += alphavantage_news(f"{code}:HK", limit)

    if use_hkex:
        rows += hkex_announcements(code, limit)

    if not rows:
        return pd.DataFrame(columns=["date", "title", "source", "sentiment", "av_sentiment"])

    df = pd.DataFrame(rows)
    # Normalize all timestamps to Asia/Hong_Kong to avoid tz-naive vs tz-aware comparison errors
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce").dt.tz_convert("Asia/Hong_Kong")
    df["date"] = df["date"].fillna(pd.Timestamp.now(tz="Asia/Hong_Kong"))
    df["title"] = df["title"].str.strip()
    df = df[df["title"].str.len() > 4]
    df = (df.drop_duplicates(subset=["title"])
            .sort_values("date", ascending=False)
            .head(limit)
            .reset_index(drop=True))
    df["sentiment"] = df["title"].map(sentiment)
    if "av_sentiment" not in df:
        df["av_sentiment"] = None
    return df


def source_report(ticker: str, name: str) -> pd.DataFrame:
    """Report item counts per news source for verify_sources.py and sidebar."""
    code = ticker.replace(".HK", "").lstrip("0") or "0"
    rows = [{"source": "Yahoo Finance", "count": len(yahoo_news(ticker, 10))}]
    rows += [
        {"source": s, "count": len(rss_news(t, f"{name} {ticker} 股價", 10, s))}
        for s, t in RSS_SOURCES.items()
    ]
    rows += [
        {"source": "Alpha Vantage", "count": len(alphavantage_news(code, 10))},
        {"source": "HKEX (best-effort)", "count": len(hkex_announcements(code, 10))},
    ]
    return pd.DataFrame(rows)