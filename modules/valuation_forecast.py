"""
modules/valuation_forecast.py - Fundamentals & valuation fetcher, 5 advanced technical
indicators (MFI, CCI, Williams %R, Ichimoku Cloud, Parabolic SAR), and statistical
upside/downside price range estimator.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fundamentals(ticker: str) -> dict[str, Any]:
    """Fetch free fundamental & analyst target data from Yahoo Finance."""
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}

    if not info:
        return {"available": False}

    def _num(key: str) -> float:
        v = info.get(key)
        try:
            return float(v) if v is not None else np.nan
        except (TypeError, ValueError):
            return np.nan

    return {
        "available": True,
        "pe": _num("trailingPE"),
        "forward_pe": _num("forwardPE"),
        "pb": _num("priceToBook"),
        "div_yield": _num("dividendYield"),
        "market_cap": _num("marketCap"),
        "roe": _num("returnOnEquity"),
        "gross_margin": _num("grossMargins"),
        "rev_growth": _num("revenueGrowth"),
        "high_52w": _num("fiftyTwoWeekHigh"),
        "low_52w": _num("fiftyTwoWeekLow"),
        "target_high": _num("targetHighPrice"),
        "target_mean": _num("targetMeanPrice"),
        "target_low": _num("targetLowPrice"),
        "analyst_count": int(info.get("numberOfAnalystOpinions") or 0),
        "rec_key": str(info.get("recommendationKey") or "").upper(),
        "sector": str(info.get("sector") or ""),
        "industry": str(info.get("industry") or ""),
    }


def _compute_parabolic_sar(
    high: np.ndarray, low: np.ndarray, af_start: float = 0.02, af_step: float = 0.02, af_max: float = 0.20
) -> tuple[float, bool]:
    """Compute latest Parabolic SAR value and boolean bullish state."""
    n = len(high)
    if n < 3:
        return float(low[-1]) if n else np.nan, True

    bull = True
    af = af_start
    ep = float(high[0])
    sar = float(low[0])

    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if bull:
            if low[i] < sar:
                bull = False
                sar = ep
                ep = float(low[i])
                af = af_start
            else:
                if high[i] > ep:
                    ep = float(high[i])
                    af = min(af + af_step, af_max)
                sar = min(sar, float(low[i - 1]))
                if i >= 2:
                    sar = min(sar, float(low[i - 2]))
        else:
            if high[i] > sar:
                bull = True
                sar = ep
                ep = float(high[i])
                af = af_start
            else:
                if low[i] < ep:
                    ep = float(low[i])
                    af = min(af + af_step, af_max)
                sar = max(sar, float(high[i - 1]))
                if i >= 2:
                    sar = max(sar, float(high[i - 2]))
    return float(sar), bull


def compute_advanced_indicators(df: pd.DataFrame) -> dict[str, Any]:
    """Compute MFI(14), CCI(20), Williams %R(14), Ichimoku Cloud, and Parabolic SAR."""
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)
    v = df["Volume"].fillna(0.0).astype(float)
    last_c = float(c.iloc[-1])

    # 1. MFI(14) - Money Flow Index (volume-weighted RSI)
    tp = (h + l + c) / 3.0
    mf = tp * v
    tp_diff = tp.diff()
    pos_mf = mf.where(tp_diff > 0, 0.0).rolling(14, min_periods=5).sum()
    neg_mf = mf.where(tp_diff < 0, 0.0).rolling(14, min_periods=5).sum()
    mfi_s = 100 - 100 / (1 + pos_mf / neg_mf.replace(0, np.nan))
    mfi = float(mfi_s.iloc[-1]) if pd.notna(mfi_s.iloc[-1]) else np.nan

    # 2. CCI(20) - Commodity Channel Index
    tp_ma = tp.rolling(20, min_periods=5).mean()
    tp_mad = (tp - tp_ma).abs().rolling(20, min_periods=5).mean()
    cci_s = (tp - tp_ma) / (0.015 * tp_mad.replace(0, np.nan))
    cci = float(cci_s.iloc[-1]) if pd.notna(cci_s.iloc[-1]) else np.nan

    # 3. Williams %R(14)
    hh14 = h.rolling(14, min_periods=5).max()
    ll14 = l.rolling(14, min_periods=5).min()
    willr_s = -100 * (hh14 - c) / (hh14 - ll14).replace(0, np.nan)
    willr = float(willr_s.iloc[-1]) if pd.notna(willr_s.iloc[-1]) else np.nan

    # 4. Ichimoku Cloud (9, 26, 52)
    tenkan = (h.rolling(9, min_periods=3).max() + l.rolling(9, min_periods=3).min()) / 2.0
    kijun = (h.rolling(26, min_periods=5).max() + l.rolling(26, min_periods=5).min()) / 2.0
    span_a = ((tenkan + kijun) / 2.0).shift(26)
    span_b = ((h.rolling(52, min_periods=10).max() + l.rolling(52, min_periods=10).min()) / 2.0).shift(26)
    sa_val = float(span_a.iloc[-1]) if pd.notna(span_a.iloc[-1]) else np.nan
    sb_val = float(span_b.iloc[-1]) if pd.notna(span_b.iloc[-1]) else np.nan

    cloud_top = max(sa_val, sb_val) if (pd.notna(sa_val) and pd.notna(sb_val)) else np.nan
    cloud_bot = min(sa_val, sb_val) if (pd.notna(sa_val) and pd.notna(sb_val)) else np.nan

    # 5. Parabolic SAR
    sar_val, sar_bull = _compute_parabolic_sar(h.tail(120).values, l.tail(120).values)

    # Summarize signals and net bias (-25 to +25)
    rows: list[dict[str, Any]] = []
    adv_score = 0

    if pd.notna(mfi):
        if mfi >= 80:
            mfi_st, mfi_note = "超買", "資金流入極熱，留意高位獲利回吐。"
            adv_score -= 3
        elif mfi >= 55:
            mfi_st, mfi_note = "資金淨流入", "量價同步偏多，資金持續承接。"
            adv_score += 5
        elif mfi <= 20:
            mfi_st, mfi_note = "超賣", "資金流出過度，短線留意技術反彈。"
            adv_score += 3
        elif mfi <= 45:
            mfi_st, mfi_note = "資金偏弱", "資金動能偏淡，買盤相對觀望。"
            adv_score -= 5
        else:
            mfi_st, mfi_note = "中性", "資金流向大致平衡。"
        rows.append({"進階指標": "MFI(14) 資金流", "數值": f"{mfi:.1f}", "狀態": mfi_st, "解說": mfi_note})

    if pd.notna(cci):
        if cci > 100:
            cci_st, cci_note = "強勢突破", "CCI 突破 +100，進入強勢加速區。"
            adv_score += 5
        elif cci < -100:
            cci_st, cci_note = "弱勢破底", "CCI 跌穿 -100，沽壓動能偏重。"
            adv_score -= 5
        else:
            cci_st, cci_note = "常態區間", "CCI 處於 -100 至 +100 常態波幅。"
        rows.append({"進階指標": "CCI(20) 順勢指標", "數值": f"{cci:+.1f}", "狀態": cci_st, "解說": cci_note})

    if pd.notna(willr):
        if willr >= -20:
            w_st, w_note = "超買區", "短線處於近 14 日高位區間，追高宜慎。"
            adv_score -= 2
        elif willr <= -80:
            w_st, w_note = "超賣區", "短線處於近 14 日低位區間，留意承接反彈。"
            adv_score += 3
        else:
            w_st, w_note = "中性", "未達極端超買或超賣水平。"
        rows.append({"進階指標": "Williams %R(14)", "數值": f"{willr:.1f}", "狀態": w_st, "解說": w_note})

    if pd.notna(cloud_top) and pd.notna(cloud_bot):
        if last_c > cloud_top:
            ic_st, ic_note = "雲帶之上（偏多）", f"股價企穩雲帶頂部（{cloud_top:.3f}）之上，中期結構偏強。"
            adv_score += 7
        elif last_c < cloud_bot:
            ic_st, ic_note = "雲帶之下（偏淡）", f"股價受壓於雲帶底部（{cloud_bot:.3f}）之下，上方壓力較重。"
            adv_score -= 7
        else:
            ic_st, ic_note = "雲帶內部（震盪）", f"股價於雲帶（{cloud_bot:.3f}–{cloud_top:.3f}）內橫行整固。"
        rows.append({"進階指標": "一目均衡表雲帶", "數值": f"{cloud_bot:.2f}–{cloud_top:.2f}", "狀態": ic_st, "解說": ic_note})

    if pd.notna(sar_val):
        if sar_bull:
            s_st, s_note = "多頭追蹤", f"SAR 位於股價下方（{sar_val:.3f}），可作移動防守參考。"
            adv_score += 5
        else:
            s_st, s_note = "空頭壓制", f"SAR 位於股價上方（{sar_val:.3f}），代表短線仍處轉弱壓制。"
            adv_score -= 5
        rows.append({"進階指標": "Parabolic SAR", "數值": f"{sar_val:.3f}", "狀態": s_st, "解說": s_note})

    return {
        "mfi": mfi,
        "cci": cci,
        "willr": willr,
        "cloud_top": cloud_top,
        "cloud_bot": cloud_bot,
        "sar": sar_val,
        "sar_bull": sar_bull,
        "adv_score": int(np.clip(adv_score, -25, 25)),
        "table": pd.DataFrame(rows),
    }


def estimate_price_range(
    df: pd.DataFrame,
    levels: dict[str, Any],
    outlook: dict[str, Any],
    adv_ind: dict[str, Any],
    fundamentals: dict[str, Any],
    news_sentiment: float | None,
    horizon_days: int = 5,
    ml_prob: float | None = None,
) -> dict[str, Any]:
    """
    Estimate statistically grounded Upside Price Range (moderate & optimistic) and
    Downside Price Range (normal pullback & extreme downside) over `horizon_days`.
    Combines ATR(14) & realized volatility scaling (sigma * sqrt(T)), technical trend tilt,
    advanced indicators, candlestick levels, analyst targets, and news sentiment.
    """
    c = float(df["Close"].iloc[-1])
    atr = float(outlook.get("atr", c * 0.025))
    atr_pct = atr / max(c, 1e-9)

    vol_20 = float(df["vol_20"].iloc[-1]) if ("vol_20" in df.columns and pd.notna(df["vol_20"].iloc[-1])) else atr_pct
    # Blend realized daily std and ATR% for a robust daily move scale
    daily_sigma = max(0.008, 0.55 * vol_20 + 0.45 * (atr_pct * 0.72))
    horizon_move = daily_sigma * np.sqrt(max(horizon_days, 1))

    # Composite directional tilt (-1.0 to +1.0)
    tech_tilt = float(outlook["score"]) / 100.0
    adv_tilt = float(adv_ind.get("adv_score", 0)) / 25.0
    weekly = outlook.get("weekly") or {}
    week_tilt = (float(weekly.get("score", 0)) / 100.0) if weekly.get("available") else 0.0
    ml_tilt = ((ml_prob - 0.5) * 2.0) if (ml_prob is not None and pd.notna(ml_prob)) else 0.0
    news_tilt = float(np.clip(news_sentiment, -1.0, 1.0)) if (news_sentiment is not None and pd.notna(news_sentiment)) else 0.0

    # Analyst consensus tilt (mild, long-term anchor)
    analyst_tilt = 0.0
    t_mean = fundamentals.get("target_mean", np.nan) if fundamentals.get("available") else np.nan
    if pd.notna(t_mean) and t_mean > 0:
        analyst_gap = (t_mean / c) - 1.0
        analyst_tilt = float(np.clip(analyst_gap * 1.5, -0.5, 0.5))

    composite_tilt = float(
        np.clip(
            0.40 * tech_tilt
            + 0.20 * adv_tilt
            + 0.15 * week_tilt
            + 0.10 * ml_tilt
            + 0.08 * news_tilt
            + 0.07 * analyst_tilt,
            -0.85,
            0.85,
        )
    )

    # Expected baseline drift (kept realistic: capped at 0.45 * horizon_move)
    drift_pct = composite_tilt * 0.42 * horizon_move
    mid_price = c * (1.0 + drift_pct)

    # Upside & Downside ranges (asymmetric according to composite_tilt)
    up_mod_pct = max(0.012, horizon_move * (0.78 + 0.25 * max(composite_tilt, 0.0)))
    up_opt_pct = max(up_mod_pct + 0.015, horizon_move * (1.38 + 0.30 * max(composite_tilt, 0.0)))

    dn_mod_pct = max(0.012, horizon_move * (0.78 + 0.25 * max(-composite_tilt, 0.0)))
    dn_ext_pct = max(dn_mod_pct + 0.015, horizon_move * (1.38 + 0.30 * max(-composite_tilt, 0.0)))

    up_mod_price = c * (1.0 + up_mod_pct)
    up_opt_price = c * (1.0 + up_opt_pct)
    dn_mod_price = max(0.001, c * (1.0 - dn_mod_pct))
    dn_ext_price = max(0.001, c * (1.0 - dn_ext_pct))

    # Calibrate gently with structural chart levels (Yin resistance / Yang support) for short horizons
    if horizon_days <= 10:
        yin_r = float(levels.get("yin_resist_price", np.nan))
        yang_s = float(levels.get("yang_support_price", np.nan))
        if pd.notna(yin_r) and c * 1.005 < yin_r < up_opt_price * 1.15:
            up_mod_price = 0.65 * up_mod_price + 0.35 * yin_r
            up_mod_pct = up_mod_price / c - 1.0
        if pd.notna(yang_s) and dn_ext_price * 0.85 < yang_s < c * 0.995:
            dn_mod_price = 0.65 * dn_mod_price + 0.35 * yang_s
            dn_mod_pct = 1.0 - dn_mod_price / c

    rr_est = up_mod_pct / max(dn_mod_pct, 1e-6)

    basis_notes = [
        f"波動模型：以近 20 日波動率與 ATR(14) 混合推算，未來 {horizon_days} 個交易日標準波幅約 ±{horizon_move:.1%}",
        f"綜合方向偏移：{composite_tilt:+.2f}（結合技術評分 {outlook['score']:+d}、進階指標 {adv_ind['adv_score']:+d}、日週共振與新聞/基本面）",
    ]
    if pd.notna(t_mean) and t_mean > 0:
        basis_notes.append(f"機構分析師共識目標價：{t_mean:,.3f}（距現價 {(t_mean/c - 1):+.1%}，共 {fundamentals.get('analyst_count', 0)} 位分析師）")
    if news_sentiment is not None and pd.notna(news_sentiment):
        basis_notes.append(f"近期新聞情感均值：{news_sentiment:+.2f}")

    return {
        "horizon_days": horizon_days,
        "current_price": c,
        "mid_price": mid_price,
        "drift_pct": drift_pct,
        "up_mod_price": up_mod_price,
        "up_mod_pct": up_mod_pct,
        "up_opt_price": up_opt_price,
        "up_opt_pct": up_opt_pct,
        "dn_mod_price": dn_mod_price,
        "dn_mod_pct": dn_mod_pct,
        "dn_ext_price": dn_ext_price,
        "dn_ext_pct": dn_ext_pct,
        "rr_est": rr_est,
        "composite_tilt": composite_tilt,
        "basis_notes": basis_notes,
    }
