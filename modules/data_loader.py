"""
modules/data_loader.py - Market data loading, ticker normalization, feature engineering,
and single-split ML fitting helpers.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

from live_quote import fetch_live_quote
from news_fetcher import get_news
from walkforward import FEATURES_LOCAL as FEATURES, make_model

COST = 0.0013

WATCHLIST: dict[str, str] = {
    "0700.HK": "騰訊控股", "9988.HK": "阿里巴巴－SW", "3690.HK": "美團－W",
    "1810.HK": "小米集團－W", "0941.HK": "中國移動", "0005.HK": "匯豐控股",
    "2318.HK": "平安保險", "0883.HK": "中國海洋石油", "0388.HK": "港交所",
    "1211.HK": "比亞迪股份", "0016.HK": "新鴻基地產", "2388.HK": "中銀香港",
}


def normalize_ticker(raw_text: str) -> str:
    """Normalize HK stock codes (e.g. 02513, 02513.HK, 700, HK.02513 -> 2513.HK, 0700.HK)."""
    s = raw_text.strip().upper()
    if not s:
        return ""
    m = re.match(r"^(?:HK[\.\:\-\s]*)?0*(\d{1,5})(?:[\.\:\-\s]*HK)?$", s)
    if m:
        return f"{int(m.group(1)):04d}.HK"
    return s


@st.cache_data(ttl=86400, show_spinner=False)
def resolve_stock_name(ticker: str) -> str:
    if ticker in WATCHLIST:
        return WATCHLIST[ticker]
    q = fetch_live_quote(ticker)
    if q and not q.get("error") and q.get("name") and q.get("name") != ticker:
        return str(q["name"])
    try:
        info = yf.Ticker(ticker).info or {}
        return str(info.get("shortName") or info.get("longName") or ticker)
    except Exception:
        return ticker


@st.cache_data(ttl=1800, show_spinner=False)
def load_price(ticker: str, period: str) -> pd.DataFrame:
    df = yf.download(
        ticker, period=period, interval="1d", auto_adjust=True, progress=False
    )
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
        raise ValueError(f"搵唔到 {ticker} 嘅數據（此股票可能已退市／除牌、停牌，或代號尚未在 Yahoo Finance 上架）")
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(
        subset=["Open", "High", "Low", "Close"]
    )


@st.cache_data(ttl=1800, show_spinner=False)
def load_hsi_benchmark() -> pd.DataFrame | None:
    """Load Hang Seng Index (^HSI) for relative strength comparison."""
    try:
        hsi = yf.download("^HSI", period="6mo", interval="1d", auto_adjust=True, progress=False)
        if isinstance(hsi.columns, pd.MultiIndex):
            hsi.columns = hsi.columns.get_level_values(0)
        hsi = hsi.dropna(how="all")
        return hsi[["Close"]] if not hsi.empty else None
    except Exception:
        return None


@st.cache_data(ttl=600, show_spinner=False)
def load_news_cached(ticker: str, stock_name: str, use_av: bool, use_hkex: bool) -> pd.DataFrame:
    return get_news(ticker, stock_name, use_av=use_av, use_hkex=use_hkex)


def load_csv(uploaded) -> pd.DataFrame:
    df = pd.read_csv(uploaded, parse_dates=[0], index_col=0)
    df.columns = [str(c).strip().title() for c in df.columns]
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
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


def make_dataset(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    fwd = df["Close"].shift(-horizon) / df["Close"] - 1
    d = build_features(df)
    d["fwd_ret"] = fwd
    d["y"] = np.where(fwd.notna(), (fwd > 0).astype(float), np.nan)
    return d.dropna(subset=FEATURES + ["fwd_ret", "y"])


def fit_single(data: pd.DataFrame, kind: str, test_frac: float, cost: float):
    min_test = 40 if len(data) >= 150 else max(10, int(len(data) * 0.2))
    n_test = max(int(len(data) * test_frac), min_test)
    tr, te = data.iloc[:-n_test], data.iloc[-n_test:]
    if len(tr) < 25 or len(te) < 5:
        return None

    model = make_model(kind)
    model.fit(tr[FEATURES], tr["y"].astype(int))
    prob = model.predict_proba(te[FEATURES])[:, 1]
    pred = (prob > 0.5).astype(int)
    y = te["y"].astype(int).values

    try:
        auc = float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else float("nan")
    except Exception:
        auc = float("nan")

    pos = pd.Series(pred, index=te.index)
    strat = pos * te["fwd_ret"] - pos.diff().abs().fillna(1) * cost
    bh = te["fwd_ret"]
    eq = (1 + strat.fillna(0)).cumprod()

    return model, te, prob, {
        "accuracy": accuracy_score(y, pred),
        "auc": auc,
        "n": len(te),
        "cm": confusion_matrix(y, pred, labels=[0, 1]),
        "策略回報": float(eq.iloc[-1] - 1),
        "BuyHold": float((1 + bh.fillna(0)).prod() - 1),
    }, strat, bh
