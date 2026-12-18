"""
tech_analysis.py - Candlestick (Yin/Yang), multi-indicator, multi-timeframe (Daily+Weekly),
Volume Profile (POC), ADX trend strength, HSI relative strength, and scenario playbook engine.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def add_full_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add MAs, RSI, MACD, Bollinger Bands, KDJ, ATR, ADX(14), and volume metrics."""
    out = df.copy()
    c = out["Close"]
    h = out["High"]
    l = out["Low"]
    v = out["Volume"]

    # Moving averages
    out["MA5"] = c.rolling(5).mean()
    out["MA10"] = c.rolling(10).mean()
    out["MA20"] = c.rolling(20).mean()
    out["MA60"] = c.rolling(60).mean()

    # RSI(14)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    out["RSI14"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    # MACD (12, 26, 9)
    fast = c.ewm(span=12, adjust=False).mean()
    slow = c.ewm(span=26, adjust=False).mean()
    out["MACD"] = fast - slow
    out["MACD_signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_hist"] = out["MACD"] - out["MACD_signal"]

    # Bollinger Bands (20, 2)
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    out["BB_mid"] = mid
    out["BB_up"] = mid + 2 * sd
    out["BB_low"] = mid - 2 * sd
    band_span = (out["BB_up"] - out["BB_low"]).replace(0, np.nan)
    out["BB_pctb"] = (c - out["BB_low"]) / band_span
    out["BB_width"] = band_span / mid.replace(0, np.nan)

    # KDJ (9, 3, 3)
    low_9 = l.rolling(9, min_periods=1).min()
    high_9 = h.rolling(9, min_periods=1).max()
    rsv = (c - low_9) / (high_9 - low_9).replace(0, np.nan) * 100
    rsv = rsv.fillna(50.0)
    out["K"] = rsv.ewm(com=2, adjust=False).mean()
    out["D"] = out["K"].ewm(com=2, adjust=False).mean()
    out["J"] = 3 * out["K"] - 2 * out["D"]

    # Volatility, ATR(14) & ADX(14)
    out["vol_20"] = c.pct_change().rolling(20).std()
    prev_c = c.shift(1)
    tr = pd.concat(
        [(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["ATR14"] = atr14

    up_move = h.diff()
    down_move = -l.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=out.index
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=out.index
    )
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr14.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr14.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    out["PLUS_DI"] = plus_di
    out["MINUS_DI"] = minus_di
    out["ADX14"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    # Volume metrics & OBV
    out["VOL_MA20"] = v.rolling(20, min_periods=1).mean()
    out["VOL_RATIO"] = v / out["VOL_MA20"].replace(0, np.nan)
    direction = np.sign(c.diff().fillna(0))
    out["OBV"] = (direction * v).cumsum()

    return out


def classify_candles(df: pd.DataFrame) -> pd.DataFrame:
    """Classify each bar as Yang/Yin/Doji and detect classical candlestick patterns."""
    rows: list[dict[str, Any]] = []
    n = len(df)
    if n == 0:
        return pd.DataFrame()

    opens = df["Open"].values
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    vols = df["Volume"].values
    vol_ma = (
        df["VOL_MA20"].values
        if "VOL_MA20" in df.columns
        else pd.Series(vols).rolling(20, min_periods=1).mean().values
    )
    ma20 = (
        df["MA20"].values
        if "MA20" in df.columns
        else pd.Series(closes).rolling(20, min_periods=1).mean().values
    )
    dates = df.index

    for i in range(n):
        o, h, l, c = float(opens[i]), float(highs[i]), float(lows[i]), float(closes[i])
        rng = max(h - l, 1e-9)
        body = abs(c - o)
        body_pct = body / max(o, 1e-9)
        body_ratio = body / rng
        upper = h - max(o, c)
        lower = min(o, c) - l
        upper_ratio = upper / rng
        lower_ratio = lower / rng
        vol_ratio = float(vols[i] / vol_ma[i]) if vol_ma[i] > 0 else 1.0

        # Base candle polarity: Yang (bullish), Yin (bearish), or Doji (neutral)
        if body_ratio <= 0.12 or body_pct < 0.002:
            candle_type = "十字星"
            polarity = 0
        elif c > o:
            candle_type = "大陽燭" if (body_ratio >= 0.65 and body_pct >= 0.025) else "陽燭"
            polarity = 1
        else:
            candle_type = "大陰燭" if (body_ratio >= 0.65 and body_pct >= 0.025) else "陰燭"
            polarity = -1

        short_trend = closes[i] - closes[i - 5] if i >= 5 else 0.0
        above_ma20 = (c >= ma20[i]) if np.isfinite(ma20[i]) else (short_trend >= 0)

        patterns: list[str] = []
        signal_score = 0

        # --- Single-candle patterns ---
        if candle_type == "十字星":
            if lower_ratio >= 0.55 and upper_ratio <= 0.15:
                patterns.append("蜻蜓十字星（低位承接）")
                signal_score += 1
            elif upper_ratio >= 0.55 and lower_ratio <= 0.15:
                patterns.append("墓碑十字星（高位遇阻）")
                signal_score -= 1
            else:
                patterns.append("十字星（多空拉鋸）")
        elif candle_type == "大陽燭":
            patterns.append("放量大陽燭" if vol_ratio >= 1.3 else "大陽燭")
            signal_score += 2 if vol_ratio >= 1.3 else 1
        elif candle_type == "大陰燭":
            patterns.append("放量大陰燭" if vol_ratio >= 1.3 else "大陰燭")
            signal_score -= 2 if vol_ratio >= 1.3 else 1

        if lower_ratio >= 0.55 and body_ratio <= 0.35 and upper_ratio <= 0.15:
            if not above_ma20 or short_trend < 0:
                patterns.append("錘頭線（低位見底訊號）")
                signal_score += 2
            else:
                patterns.append("吊頸線（高位警惕回吐）")
                signal_score -= 1

        if upper_ratio >= 0.55 and body_ratio <= 0.35 and lower_ratio <= 0.15:
            if above_ma20 or short_trend > 0:
                patterns.append("射擊之星（高位遇阻回落）")
                signal_score -= 2
            else:
                patterns.append("倒轉錘頭（低位試探反彈）")
                signal_score += 1

        # --- Two-candle patterns ---
        if i >= 1:
            po, pc = float(opens[i - 1]), float(closes[i - 1])
            p_body = abs(pc - po)
            p_mid = (po + pc) / 2.0
            if pc < po and c > o and o <= pc and c >= po and body > p_body * 1.05:
                patterns.append("陽包陰（穿頭破腳轉強）")
                signal_score += 3
            elif pc > po and c < o and o >= pc and c <= po and body > p_body * 1.05:
                patterns.append("陰包陽（穿頭破腳轉弱）")
                signal_score -= 3
            elif pc < po and c > o and o < pc and c > p_mid and c < po and body_pct >= 0.015:
                patterns.append("曙光初現（反彈訊號）")
                signal_score += 2
            elif pc > po and c < o and o > pc and c < p_mid and c > po and body_pct >= 0.015:
                patterns.append("烏雲蓋頂（受壓轉弱）")
                signal_score -= 2

        # --- Three-candle patterns ---
        if i >= 2:
            o2, c2 = float(opens[i - 2]), float(closes[i - 2])
            o1, c1 = float(opens[i - 1]), float(closes[i - 1])
            rng1 = max(float(highs[i - 1] - lows[i - 1]), 1e-9)
            body1_ratio = abs(c1 - o1) / rng1
            if c2 < o2 and body1_ratio <= 0.35 and c > o and c > (o2 + c2) / 2.0:
                patterns.append("早晨之星（三日見底轉勢）")
                signal_score += 3
            elif c2 > o2 and body1_ratio <= 0.35 and c < o and c < (o2 + c2) / 2.0:
                patterns.append("黃昏之星（三日見頂警號）")
                signal_score -= 3
            elif c2 > o2 and c1 > o1 and c > o and c > c1 > c2 and o > o1 > o2:
                patterns.append("紅三兵（連陽推進）")
                signal_score += 2
            elif c2 < o2 and c1 < o1 and c < o and c < c1 < c2 and o < o1 < o2:
                patterns.append("三隻烏鴉（連陰下挫）")
                signal_score -= 2

        rows.append(
            {
                "date": dates[i],
                "Open": o,
                "High": h,
                "Low": l,
                "Close": c,
                "candle_type": candle_type,
                "polarity": polarity,
                "body_pct": body_pct,
                "body_ratio": body_ratio,
                "upper_ratio": upper_ratio,
                "lower_ratio": lower_ratio,
                "vol_ratio": vol_ratio,
                "pattern": "、".join(patterns) if patterns else candle_type,
                "signal_score": signal_score,
            }
        )

    return pd.DataFrame(rows).set_index("date")


def compute_volume_profile(df: pd.DataFrame, lookback: int = 60, bins: int = 16) -> dict[str, Any]:
    """Estimate Point of Control (POC) and heavy volume node price range over lookback."""
    sub = df.tail(lookback)
    if sub.empty:
        return {"poc_price": np.nan, "va_low": np.nan, "va_high": np.nan}

    p_min = float(sub["Low"].min())
    p_max = float(sub["High"].max())
    if p_max <= p_min:
        return {"poc_price": p_min, "va_low": p_min, "va_high": p_max}

    edges = np.linspace(p_min, p_max, bins + 1)
    typical = (sub["High"] + sub["Low"] + sub["Close"]) / 3.0
    bin_idx = np.clip(np.digitize(typical.values, edges) - 1, 0, bins - 1)
    vol_by_bin = np.zeros(bins, dtype=float)
    for b_i, v_i in zip(bin_idx, sub["Volume"].fillna(0).values):
        vol_by_bin[b_i] += float(v_i)

    poc_bin = int(np.argmax(vol_by_bin))
    poc_price = float((edges[poc_bin] + edges[poc_bin + 1]) / 2.0)

    # Value area covering ~70% of volume around POC
    total_v = float(vol_by_bin.sum())
    lo_b, hi_b = poc_bin, poc_bin
    cum_v = vol_by_bin[poc_bin]
    while total_v > 0 and cum_v / total_v < 0.70 and (lo_b > 0 or hi_b < bins - 1):
        left_v = vol_by_bin[lo_b - 1] if lo_b > 0 else -1.0
        right_v = vol_by_bin[hi_b + 1] if hi_b < bins - 1 else -1.0
        if left_v >= right_v and lo_b > 0:
            lo_b -= 1
            cum_v += vol_by_bin[lo_b]
        elif hi_b < bins - 1:
            hi_b += 1
            cum_v += vol_by_bin[hi_b]
        else:
            break

    return {
        "poc_price": poc_price,
        "va_low": float(edges[lo_b]),
        "va_high": float(edges[hi_b + 1]),
    }


def find_key_yin_yang_levels(
    df: pd.DataFrame, candles: pd.DataFrame, lookback: int = 60
) -> dict[str, Any]:
    """Identify key Yang support, Yin resistance, swing high/low, Fibonacci, and Volume POC."""
    sub_df = df.tail(lookback)
    sub_c = candles.tail(lookback)
    last_close = float(sub_df["Close"].iloc[-1])

    yang_bars = sub_c[sub_c["polarity"] == 1].copy()
    yang_bars["strength"] = yang_bars["body_pct"] * np.clip(yang_bars["vol_ratio"], 0.6, 3.0)

    yin_bars = sub_c[sub_c["polarity"] == -1].copy()
    yin_bars["strength"] = yin_bars["body_pct"] * np.clip(yin_bars["vol_ratio"], 0.6, 3.0)

    yang_support_row = None
    yang_below = yang_bars[yang_bars["Open"] <= last_close * 1.01]
    if not yang_below.empty:
        yang_support_row = yang_below.sort_values("strength", ascending=False).iloc[0]
    elif not yang_bars.empty:
        yang_support_row = yang_bars.sort_values("strength", ascending=False).iloc[0]

    yin_resist_row = None
    yin_above = yin_bars[yin_bars["Open"] >= last_close * 0.99]
    if not yin_above.empty:
        yin_resist_row = yin_above.sort_values("strength", ascending=False).iloc[0]
    elif not yin_bars.empty:
        yin_resist_row = yin_bars.sort_values("strength", ascending=False).iloc[0]

    recent_20 = sub_df.tail(20)
    swing_high_20 = float(recent_20["High"].max())
    swing_low_20 = float(recent_20["Low"].min())

    swing_high_60 = float(sub_df["High"].max())
    swing_low_60 = float(sub_df["Low"].min())
    span_60 = max(swing_high_60 - swing_low_60, 1e-9)
    fib_382 = swing_high_60 - 0.382 * span_60
    fib_500 = swing_high_60 - 0.500 * span_60
    fib_618 = swing_high_60 - 0.618 * span_60

    vp = compute_volume_profile(df, lookback=lookback)

    recent_10 = sub_c.tail(10)
    yang_10 = int((recent_10["polarity"] == 1).sum())
    yin_10 = int((recent_10["polarity"] == -1).sum())
    doji_10 = int((recent_10["polarity"] == 0).sum())

    recent_20_c = sub_c.tail(20)
    yang_20 = int((recent_20_c["polarity"] == 1).sum())
    yin_20 = int((recent_20_c["polarity"] == -1).sum())

    last_pol = int(sub_c["polarity"].iloc[-1])
    streak = 0
    for pol in reversed(sub_c["polarity"].values):
        if int(pol) == last_pol:
            streak += 1
        else:
            break
    streak_label = (
        f"連陽 {streak} 日"
        if last_pol == 1
        else (f"連陰 {streak} 日" if last_pol == -1 else f"十字星 {streak} 日")
    )

    yang_support_price = float(yang_support_row["Open"]) if yang_support_row is not None else swing_low_20
    yang_support_low = float(yang_support_row["Low"]) if yang_support_row is not None else swing_low_20
    yang_support_date = yang_support_row.name.strftime("%Y-%m-%d") if yang_support_row is not None else "-"

    yin_resist_price = float(yin_resist_row["Open"]) if yin_resist_row is not None else swing_high_20
    yin_resist_high = float(yin_resist_row["High"]) if yin_resist_row is not None else swing_high_20
    yin_resist_date = yin_resist_row.name.strftime("%Y-%m-%d") if yin_resist_row is not None else "-"

    return {
        "last_close": last_close,
        "yang_10": yang_10,
        "yin_10": yin_10,
        "doji_10": doji_10,
        "yang_20": yang_20,
        "yin_20": yin_20,
        "streak_label": streak_label,
        "yang_support_price": yang_support_price,
        "yang_support_low": yang_support_low,
        "yang_support_date": yang_support_date,
        "yin_resist_price": yin_resist_price,
        "yin_resist_high": yin_resist_high,
        "yin_resist_date": yin_resist_date,
        "swing_high_20": swing_high_20,
        "swing_low_20": swing_low_20,
        "swing_high_60": swing_high_60,
        "swing_low_60": swing_low_60,
        "fib_382": fib_382,
        "fib_500": fib_500,
        "fib_618": fib_618,
        "poc_price": vp["poc_price"],
        "va_low": vp["va_low"],
        "va_high": vp["va_high"],
    }


def analyze_weekly_timeframe(df: pd.DataFrame) -> dict[str, Any]:
    """Resample daily OHLCV into Weekly candles to assess medium-term trend resonance."""
    if not isinstance(df.index, pd.DatetimeIndex) or len(df) < 25:
        return {
            "available": False,
            "score": 0,
            "direction": "週線樣本不足",
            "summary": "上市時間較短，暫未有足夠週線數據判斷中期趨勢。",
            "weekly_candle": "-",
        }

    w = df.resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna(subset=["Open", "Close"])

    if len(w) < 6:
        return {
            "available": False,
            "score": 0,
            "direction": "週線樣本不足",
            "summary": "上市週數少於 6 週，暫未能評估週線趨勢。",
            "weekly_candle": "-",
        }

    w["MA5"] = w["Close"].rolling(5).mean()
    w["MA10"] = w["Close"].rolling(10).mean()
    w["MA20"] = w["Close"].rolling(20).mean()
    fast = w["Close"].ewm(span=12, adjust=False).mean()
    slow = w["Close"].ewm(span=26, adjust=False).mean()
    w["MACD"] = fast - slow
    w["MACD_sig"] = w["MACD"].ewm(span=9, adjust=False).mean()

    last_w = w.iloc[-1]
    wc = float(last_w["Close"])
    wo = float(last_w["Open"])
    w_candle = "週陽燭" if wc > wo * 1.002 else ("週陰燭" if wc < wo * 0.998 else "週十字星")

    score = 0
    notes: list[str] = [f"本週暫呈「{w_candle}」"]
    if wc > wo:
        score += 15
    elif wc < wo:
        score -= 15

    if pd.notna(last_w["MA5"]):
        if wc > last_w["MA5"]:
            score += 20
            notes.append("企於 5 週線之上")
        else:
            score -= 20
            notes.append("受制於 5 週線之下")

    if pd.notna(last_w["MA20"]):
        if wc > last_w["MA20"]:
            score += 25
            notes.append("穩守 20 週中線之上")
        else:
            score -= 25
            notes.append("處於 20 週中線下方")

    if last_w["MACD"] > last_w["MACD_sig"]:
        score += 20
        notes.append("週線 MACD 牛差")
    else:
        score -= 20
        notes.append("週線 MACD 熊差")

    score = int(np.clip(score, -100, 100))
    if score >= 25:
        direction = "週線趨向升勢（中線偏多）"
    elif score <= -25:
        direction = "週線趨向跌勢（中線偏淡）"
    else:
        direction = "週線橫行整固（中線中性）"

    return {
        "available": True,
        "score": score,
        "direction": direction,
        "summary": "；".join(notes) + "。",
        "weekly_candle": w_candle,
        "weeks": len(w),
    }


def analyze_relative_strength(
    stock_df: pd.DataFrame, hsi_df: pd.DataFrame | None
) -> dict[str, Any]:
    """Compare stock performance against Hang Seng Index (^HSI) over 5d and 20d."""
    if hsi_df is None or hsi_df.empty or len(stock_df) < 6:
        return {"available": False, "label": "未能對比恒指", "note": "暫未能取得恒生指數數據作強弱對比。"}

    s_close = stock_df["Close"].copy()
    h_close = hsi_df["Close"].copy()
    # Normalize tz so indexes align cleanly
    if s_close.index.tz is not None:
        s_close.index = s_close.index.tz_localize(None)
    if h_close.index.tz is not None:
        h_close.index = h_close.index.tz_localize(None)

    joined = pd.concat({"stock": s_close, "hsi": h_close}, axis=1).dropna()
    if len(joined) < 6:
        return {"available": False, "label": "未能對比恒指", "note": "共同交易日數不足。"}

    r5_s = float(joined["stock"].iloc[-1] / joined["stock"].iloc[-6] - 1)
    r5_h = float(joined["hsi"].iloc[-1] / joined["hsi"].iloc[-6] - 1)
    alpha_5 = r5_s - r5_h

    if len(joined) >= 21:
        r20_s = float(joined["stock"].iloc[-1] / joined["stock"].iloc[-21] - 1)
        r20_h = float(joined["hsi"].iloc[-1] / joined["hsi"].iloc[-21] - 1)
        alpha_20 = r20_s - r20_h
    else:
        r20_s, r20_h, alpha_20 = np.nan, np.nan, np.nan

    if alpha_5 >= 0.02 and (np.isnan(alpha_20) or alpha_20 >= 0.02):
        label = "明顯跑贏恒指（強勢股）"
        note = f"近 5 日跑贏恒指 {alpha_5:+.2%}" + (f"，近 20 日跑贏 {alpha_20:+.2%}" if not np.isnan(alpha_20) else "") + "，反映資金相對偏好此股。"
    elif alpha_5 <= -0.02 and (np.isnan(alpha_20) or alpha_20 <= -0.02):
        label = "明顯跑輸恒指（弱勢股）"
        note = f"近 5 日跑輸恒指 {alpha_5:+.2%}" + (f"，近 20 日跑輸 {alpha_20:+.2%}" if not np.isnan(alpha_20) else "") + "，資金表現較大市遜色。"
    else:
        label = "與恒指表現同步"
        note = f"近 5 日相對恒指超額表現 {alpha_5:+.2%}" + (f"（20 日 {alpha_20:+.2%}）" if not np.isnan(alpha_20) else "") + "，走勢主要跟隨大市氣氛。"

    return {
        "available": True,
        "alpha_5": alpha_5,
        "alpha_20": alpha_20,
        "stock_5": r5_s,
        "hsi_5": r5_h,
        "label": label,
        "note": note,
    }


def analyze_trend_outlook(
    df: pd.DataFrame,
    candles: pd.DataFrame,
    levels: dict[str, Any],
    ml_prob: float | None = None,
    weekly: dict[str, Any] | None = None,
    rel_hsi: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluate all technical dimensions and produce a transparent composite score (-100 to +100),
    radar normalized scores (0-100), multi-timeframe resonance verdict, key price ladder,
    and 3-scenario strategy playbook.
    """
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last
    last_c = candles.iloc[-1]
    c = float(last["Close"])

    dimensions: list[dict[str, Any]] = []

    # 1. Candlestick & recent 3-bar pattern score (max 20)
    recent_sig = int(candles["signal_score"].tail(3).sum())
    c_score = int(np.clip(recent_sig * 5, -20, 20))
    if c_score >= 8:
        c_state = "偏多"
        c_desc = f"最新為「{last_c['pattern']}」，近 3 日出現轉強陽燭訊號，買盤承接力佔優。"
    elif c_score <= -8:
        c_state = "偏淡"
        c_desc = f"最新為「{last_c['pattern']}」，近 3 日出現沽壓陰燭訊號，短線賣壓較重。"
    else:
        c_state = "中性"
        c_desc = f"最新為「{last_c['pattern']}」，短線陰陽燭多空拉鋸，未見單邊壓倒性形態。"
    dimensions.append({"指標": "陰陽燭形態", "狀態": c_state, "分數": c_score, "滿分": 20, "解說": c_desc})

    # 2. Yin/Yang positional balance & key zone + POC position (max 15)
    y_diff = levels["yang_10"] - levels["yin_10"]
    zone_score = int(np.clip(y_diff * 2, -9, 9))
    if c >= levels["yin_resist_price"]:
        zone_score += 4
        z_extra = f"現價已企於近期大陰燭頂部（{levels['yin_resist_price']:.3f}）之上，成功消化前蟹貨阻力。"
    elif c <= levels["yang_support_price"]:
        zone_score -= 4
        z_extra = f"現價跌至近期大陽燭支撐位（{levels['yang_support_price']:.3f}）附近或下方，需提防失守轉弱。"
    else:
        z_extra = (
            f"現價處於陽燭支撐位（{levels['yang_support_price']:.3f}）與"
            f"陰燭阻力位（{levels['yin_resist_price']:.3f}）之間運行。"
        )
    poc = levels.get("poc_price", np.nan)
    if pd.notna(poc):
        if c >= poc:
            zone_score += 2
            z_extra += f" 企穩籌碼密集峰 POC（{poc:.3f}）之上，籌碼具托底作用。"
        else:
            zone_score -= 2
            z_extra += f" 位於籌碼密集峰 POC（{poc:.3f}）之下，上方套牢盤偏重。"
    zone_score = int(np.clip(zone_score, -15, 15))
    z_state = "偏多" if zone_score >= 5 else ("偏淡" if zone_score <= -5 else "中性")
    z_desc = f"近 10 日 {levels['yang_10']} 陽 {levels['yin_10']} 陰（{levels['streak_label']}）。{z_extra}"
    dimensions.append({"指標": "陰陽燭位與籌碼", "狀態": z_state, "分數": zone_score, "滿分": 15, "解說": z_desc})

    # 3. Moving Average alignment (max 20)
    ma5, ma20, ma60 = last.get("MA5"), last.get("MA20"), last.get("MA60")
    ma_score = 0
    ma_notes: list[str] = []
    if pd.notna(ma5) and pd.notna(ma20):
        if c > ma5 > ma20:
            ma_score += 10
            ma_notes.append("股價企穩 MA5 及 MA20 之上，短線走勢偏強")
        elif c < ma5 < ma20:
            ma_score -= 10
            ma_notes.append("股價受壓於 MA5 及 MA20 之下，短線偏弱")
        else:
            ma_notes.append("短線均線（MA5/MA20）交纏，方向尚在醞釀")

        p_ma5, p_ma20 = prev.get("MA5"), prev.get("MA20")
        if pd.notna(p_ma5) and pd.notna(p_ma20):
            if p_ma5 <= p_ma20 and ma5 > ma20:
                ma_score += 5
                ma_notes.append("剛出現 MA5/MA20 黃金交叉")
            elif p_ma5 >= p_ma20 and ma5 < ma20:
                ma_score -= 5
                ma_notes.append("剛出現 MA5/MA20 死亡交叉")

    if pd.notna(ma20) and pd.notna(ma60):
        if ma20 > ma60 and c > ma60:
            ma_score += 8
            ma_notes.append("中期呈多頭排列（MA20 > MA60）")
        elif ma20 < ma60 and c < ma60:
            ma_score -= 8
            ma_notes.append("中期呈空頭排列（MA20 < MA60）")
        else:
            ma_notes.append("中期趨勢處於轉換期")

    ma_score = int(np.clip(ma_score, -20, 20))
    ma_state = "偏多" if ma_score >= 6 else ("偏淡" if ma_score <= -6 else "中性")
    dimensions.append({
        "指標": "均線趨勢 (MA)",
        "狀態": ma_state,
        "分數": ma_score,
        "滿分": 20,
        "解說": "；".join(ma_notes) + "。" if ma_notes else "上市日數較短，均線數據尚待累積。",
    })

    # 4. MACD Momentum (max 15)
    macd_v, macd_sig, macd_h = last.get("MACD"), last.get("MACD_signal"), last.get("MACD_hist")
    prev_h = prev.get("MACD_hist")
    macd_score = 0
    if pd.notna(macd_v) and pd.notna(macd_sig) and pd.notna(macd_h):
        if macd_v > macd_sig:
            macd_score += 7
            m_txt = "MACD 位於訊號線之上（牛差）"
        else:
            macd_score -= 7
            m_txt = "MACD 位於訊號線之下（熊差）"

        if pd.notna(prev_h):
            if prev_h <= 0 < macd_h:
                macd_score += 6
                m_txt += "，並剛出現 MACD 黃金交叉"
            elif prev_h >= 0 > macd_h:
                macd_score -= 6
                m_txt += "，並剛出現 MACD 死亡交叉"
            elif macd_h > prev_h and macd_h > 0:
                macd_score += 3
                m_txt += "，正動能持續擴大"
            elif macd_h < prev_h and macd_h < 0:
                macd_score -= 3
                m_txt += "，負動能仍在擴大"
        if macd_v > 0:
            macd_score += 2
            m_txt += "（零軸上方強勢區）"
        else:
            macd_score -= 2
            m_txt += "（零軸下方弱勢區）"
        m_txt += "。"
    else:
        m_txt = "MACD 數據不足。"
    macd_score = int(np.clip(macd_score, -15, 15))
    macd_state = "偏多" if macd_score >= 5 else ("偏淡" if macd_score <= -5 else "中性")
    dimensions.append({"指標": "MACD 動能", "狀態": macd_state, "分數": macd_score, "滿分": 15, "解說": m_txt})

    # 5. RSI(14) Strength (max 10)
    rsi = last.get("RSI14")
    rsi_score = 0
    if pd.notna(rsi):
        r = float(rsi)
        if r >= 75:
            rsi_score = -4
            r_txt = f"RSI(14) = {r:.1f}，已進入嚴重超買區，升勢雖強但短線回吐風險偏高。"
        elif r >= 55:
            rsi_score = 7
            r_txt = f"RSI(14) = {r:.1f}，處於健康強勢區，買盤動能佔優。"
        elif r >= 45:
            rsi_score = 0
            r_txt = f"RSI(14) = {r:.1f}，處於 50 中軸拉鋸區，方向未明。"
        elif r >= 28:
            rsi_score = -7
            r_txt = f"RSI(14) = {r:.1f}，處於偏弱區，沽壓佔主導。"
        else:
            rsi_score = 4
            r_txt = f"RSI(14) = {r:.1f}，跌入超賣區，短線有機會出現技術反彈。"
    else:
        r_txt = "RSI 數據不足。"
    rsi_state = "偏多" if rsi_score >= 4 else ("偏淡" if rsi_score <= -4 else "中性")
    dimensions.append({"指標": "RSI(14) 強弱", "狀態": rsi_state, "分數": rsi_score, "滿分": 10, "解說": r_txt})

    # 6. KDJ Turning Points (max 10)
    k_val, d_val, j_val = last.get("K"), last.get("D"), last.get("J")
    pk_val, pd_val = prev.get("K"), prev.get("D")
    kdj_score = 0
    if pd.notna(k_val) and pd.notna(d_val):
        kv, dv, jv = float(k_val), float(d_val), float(j_val)
        if kv > dv:
            kdj_score += 5
            k_txt = f"K={kv:.1f} > D={dv:.1f}（J={jv:.1f}），短線偏強"
            if pd.notna(pk_val) and pd.notna(pd_val) and pk_val <= pd_val:
                kdj_score += 4
                k_txt += "，剛出現 KDJ 金叉"
        else:
            kdj_score -= 5
            k_txt = f"K={kv:.1f} < D={dv:.1f}（J={jv:.1f}），短線偏弱"
            if pd.notna(pk_val) and pd.notna(pd_val) and pk_val >= pd_val:
                kdj_score -= 4
                k_txt += "，剛出現 KDJ 死叉"
        if jv > 100:
            kdj_score -= 3
            k_txt += "，留意 J 值高於 100 短線超買"
        elif jv < 0:
            kdj_score += 3
            k_txt += "，J 值低於 0 屬短線超賣"
        k_txt += "。"
    else:
        k_txt = "KDJ 數據不足。"
    kdj_score = int(np.clip(kdj_score, -10, 10))
    kdj_state = "偏多" if kdj_score >= 4 else ("偏淡" if kdj_score <= -4 else "中性")
    dimensions.append({"指標": "KDJ 隨機指標", "狀態": kdj_state, "分數": kdj_score, "滿分": 10, "解說": k_txt})

    # 7. Bollinger Bands & Volume-Price synergy (max 10)
    pctb = last.get("BB_pctb")
    bb_w = last.get("BB_width")
    vr = float(last.get("VOL_RATIO", 1.0)) if pd.notna(last.get("VOL_RATIO")) else 1.0
    day_ret = float(c / float(prev["Close"]) - 1) if len(df) >= 2 and prev["Close"] > 0 else 0.0
    bv_score = 0
    bv_notes: list[str] = []

    if pd.notna(pctb):
        pb = float(pctb)
        if pb > 0.95:
            bv_score += 2
            bv_notes.append("股價貼近或突破布林上軌（強勢推進但留意乖離）")
        elif pb >= 0.55:
            bv_score += 4
            bv_notes.append("股價穩守布林中軌上方")
        elif pb <= 0.05:
            bv_score -= 2
            bv_notes.append("股價貼近或跌穿布林下軌（弱勢但留意超跌反彈）")
        elif pb <= 0.45:
            bv_score -= 4
            bv_notes.append("股價位於布林中軌下方偏弱運行")
        else:
            bv_notes.append("股價於布林中軌附近震盪")
        if pd.notna(bb_w) and float(bb_w) < 0.08:
            bv_notes.append("布林帶寬收窄，隨時有單邊突破")

    if day_ret > 0.003 and vr >= 1.25:
        bv_score += 6
        bv_notes.append(f"量比 {vr:.2f}x 呈「價升量增」，資金追入配合良好")
    elif day_ret > 0.003 and vr < 0.75:
        bv_score -= 2
        bv_notes.append(f"量比 {vr:.2f}x 呈「價升量縮」，升勢動能略嫌不足")
    elif day_ret < -0.003 and vr >= 1.25:
        bv_score -= 6
        bv_notes.append(f"量比 {vr:.2f}x 呈「價跌量增」，沽壓放大需提防延續")
    elif day_ret < -0.003 and vr < 0.75:
        bv_score += 2
        bv_notes.append(f"量比 {vr:.2f}x 呈「價跌量縮」，市場較惜售、沽壓不算重")
    else:
        bv_notes.append(f"量比 {vr:.2f}x，成交表現平穩")

    bv_score = int(np.clip(bv_score, -10, 10))
    bv_state = "偏多" if bv_score >= 4 else ("偏淡" if bv_score <= -4 else "中性")
    dimensions.append({
        "指標": "布林通道與量價",
        "狀態": bv_state,
        "分數": bv_score,
        "滿分": 10,
        "解說": "；".join(bv_notes) + "。",
    })

    # Add normalized 0-100 strength score for Radar chart
    for d in dimensions:
        d["多頭強度(0-100)"] = round((d["分數"] + d["滿分"]) / (2 * d["滿分"]) * 100, 1)

    total_score = int(np.clip(sum(d["分數"] for d in dimensions), -100, 100))

    # ADX trend regime check
    adx = float(last["ADX14"]) if pd.notna(last.get("ADX14")) else np.nan
    if pd.notna(adx):
        if adx >= 25:
            regime_label = f"明確趨勢市（ADX={adx:.1f}）"
            regime_note = "ADX 高於 25，代表目前屬單邊趨勢環境，均線與順勢突破訊號可信度較高。"
        elif adx >= 18:
            regime_label = f"趨勢醞釀中（ADX={adx:.1f}）"
            regime_note = "ADX 處於 18–25，趨勢動能正在形成或轉折，宜結合量能確認突破。"
        else:
            regime_label = f"震盪橫行市（ADX={adx:.1f}）"
            regime_note = "ADX 低於 18，代表目前屬無方向震盪市，切忌追高殺低，宜以區間支撐阻力操作。"
    else:
        regime_label = "趨勢強度待觀察"
        regime_note = "交易日數較短，ADX 趨勢強度尚在累積。"

    # Daily + Weekly multi-timeframe resonance
    resonance_label = "單週期評估（日線）"
    resonance_note = ""
    if weekly and weekly.get("available"):
        ws = weekly["score"]
        if total_score >= 12 and ws >= 25:
            resonance_label = "日週共振向上（順風格局）"
            resonance_note = "日線與週線同步趨向偏升，中短線方向一致，屬較健康的順風走勢。"
        elif total_score <= -12 and ws <= -25:
            resonance_label = "日週共振向下（全面逆風）"
            resonance_note = "日線與週線同步趨向偏淡，上方壓力重重，操作應以防守避險為主。"
        elif total_score < 12 and ws >= 25:
            resonance_label = "週線偏多、日線回調（回吐觀察）"
            resonance_note = "中期週線結構仍佳，但短線日線正在回調或整固，可留意回踩陽燭支撐位有否止跌訊號。"
        elif total_score > -12 and ws <= -25:
            resonance_label = "週線偏淡、日線反彈（逆勢反彈）"
            resonance_note = "短線雖有反彈，但中線週線仍處弱勢，反彈至陰燭阻力位或均線時須提防遇阻回落。"
        else:
            resonance_label = "日週拉鋸震盪（方向待定）"
            resonance_note = "日線與週線均未形成單邊趨勢，耐心等待放量突破關鍵陰陽燭位再作決定。"

    if total_score >= 35:
        direction = "明確趨向升勢（偏多）"
        tone = "success"
        outlook_summary = (
            f"綜合各項陰陽燭與技術指標得分為 **+{total_score} 分**，整體走勢**趨向偏升**。"
            f"多頭結構佔優，短線可重點留意下方陽燭支撐位 **{levels['yang_support_price']:.3f}** "
            f"（若回調不破代表買盤承接仍強），上方阻力留意陰燭頂部 **{levels['yin_resist_price']:.3f}** "
            f"及 20 日高位 **{levels['swing_high_20']:.3f}**。"
        )
    elif total_score >= 12:
        direction = "溫和趨向偏升（謹慎看多）"
        tone = "success"
        outlook_summary = (
            f"綜合得分為 **+{total_score} 分**，走勢**輕微趨向偏升**但尚未全面單邊爆發。"
            f"若能放量企穩於陰燭阻力位 **{levels['yin_resist_price']:.3f}** 之上，有望進一步打開上升空間；"
            f"反之若失守陽燭支撐位 **{levels['yang_support_price']:.3f}**，則有機會重回區間震盪。"
        )
    elif total_score <= -35:
        direction = "明確趨向跌勢（偏淡）"
        tone = "error"
        outlook_summary = (
            f"綜合各項陰陽燭與技術指標得分為 **{total_score} 分**，整體走勢**趨向偏跌**。"
            f"沽壓與均線壓力較明顯，短線防守重點先看陽燭支撐位 **{levels['yang_support_price']:.3f}** "
            f"及 20 日低位 **{levels['swing_low_20']:.3f}**；在未重新收復陰燭阻力位 **{levels['yin_resist_price']:.3f}** "
            f"前，切忌盲目撈底。"
        )
    elif total_score <= -12:
        direction = "溫和趨向偏跌（謹慎偏淡）"
        tone = "warning"
        outlook_summary = (
            f"綜合得分為 **{total_score} 分**，走勢**輕微趨向偏弱**。"
            f"上方陰燭阻力位 **{levels['yin_resist_price']:.3f}** 仍具壓制力，下方關注陽燭支撐位 "
            f"**{levels['yang_support_price']:.3f}** 能否守住，以判斷會否止跌回穩。"
        )
    else:
        direction = "橫行拉鋸（震盪待變）"
        tone = "info"
        outlook_summary = (
            f"綜合得分為 **{total_score:+d} 分**，目前屬於**多空拉鋸／橫行整固格局**，方向未算明朗。"
            f"建議密切留意區間突破方向：向上放量突破陰燭阻力位 **{levels['yin_resist_price']:.3f}** 會趨向轉強；"
            f"向下跌穿陽燭支撐位 **{levels['yang_support_price']:.3f}** 則會趨向轉弱。"
        )

    # Cross-check note against ML probability
    ml_note = ""
    if ml_prob is not None:
        if (total_score >= 12 and ml_prob >= 0.55) or (total_score <= -12 and ml_prob <= 0.45):
            ml_note = f"模型交叉印證：ML 預測升機率為 {ml_prob:.1%}，與技術面方向一致。"
        elif (total_score >= 12 and ml_prob <= 0.45) or (total_score <= -12 and ml_prob >= 0.55):
            ml_note = f"模型分歧提醒：ML 預測升機率為 {ml_prob:.1%}，與技術圖表方向相反，代表短線訊號存在分歧，宜減低信心並保持觀望。"
        else:
            ml_note = f"模型參考：ML 預測升機率為 {ml_prob:.1%}（屬中性區間）。"

    # Build Key Price Ladder (sorted high -> low)
    atr = float(last["ATR14"]) if pd.notna(last.get("ATR14")) else c * 0.025
    atr_pct = atr / max(c, 1e-9)
    stop_ref = min(levels["yang_support_low"], c - 1.5 * atr)
    target_ref = max(levels["yin_resist_high"], levels["swing_high_20"], c + 2.0 * atr)

    ladder_items = [
        ("20日波幅高位", levels["swing_high_20"], "短線前頂阻力"),
        ("陰燭阻力位（起跌頂）", levels["yin_resist_price"], f"主力沽壓／蟹貨頂（{levels['yin_resist_date']}）"),
        ("主力籌碼峰 (POC)", levels["poc_price"], "近 60 日最大成交密集區"),
        ("目前收市價", c, "現價位置"),
        ("MA20 月線", float(ma20) if pd.notna(ma20) else np.nan, "中期強弱分水嶺"),
        ("黃金分割 0.500", levels["fib_500"], "60 日波幅中軸參考"),
        ("陽燭支撐位（起漲底）", levels["yang_support_price"], f"主力買盤成本底（{levels['yang_support_date']}）"),
        ("20日波幅低位", levels["swing_low_20"], "短線重要防守位"),
        ("ATR 防守參考線", stop_ref, f"以 1.5x ATR（日均波幅 {atr_pct:.1%}）估算"),
    ]
    ladder_rows = []
    for name, price, desc in ladder_items:
        if pd.notna(price) and price > 0:
            dist = (price / c - 1) * 100
            pos_tag = "📍 現價" if name == "目前收市價" else ("🔺 上方阻力" if price > c else "🔻 下方支撐")
            ladder_rows.append({
                "價位名稱": name,
                "價格": round(float(price), 3),
                "距現價": f"{dist:+.2f}%",
                "位置": pos_tag,
                "技術意義": desc,
            })
    price_ladder = pd.DataFrame(ladder_rows).sort_values("價格", ascending=False).reset_index(drop=True)

    # Risk-reward estimate based on current price, target_ref, and stop_ref
    upside = max(target_ref - c, 0.0)
    downside = max(c - stop_ref, 1e-6)
    rr_ratio = upside / downside

    # 3-Scenario Actionable Playbook (Educational / Research framing)
    breakout_trigger = max(levels["yin_resist_price"], c * 1.01)
    pullback_low = min(levels["yang_support_price"], float(ma20) if pd.notna(ma20) else levels["yang_support_price"])
    pullback_high = max(levels["yang_support_price"], float(ma20) if pd.notna(ma20) else levels["yang_support_price"])

    playbook = [
        {
            "scenario": "情境 A｜順風突破劇本（偏多觀察）",
            "trigger": f"放量陽燭收市企穩 **{breakout_trigger:,.3f}**（陰燭阻力位）之上，且成交量達 20 日均量 1.25 倍以上。",
            "target": f"上方先看 **{target_ref:,.3f}**（潛在空間 {(target_ref / c - 1):+.1%}）。",
            "guard": f"突破後防守位可上移至 **{breakout_trigger * 0.985:,.3f}** 附近，防範假突破回吐。",
        },
        {
            "scenario": "情境 B｜回調承接劇本（逢低留意）",
            "trigger": f"股價縮量回踩 **{pullback_low:,.3f} – {pullback_high:,.3f}**（陽燭支撐位／MA20 區間），並出現錘頭線或陽包陰止跌訊號。",
            "target": f"反彈首目標看陰燭阻力位 **{levels['yin_resist_price']:,.3f}**，進一步看 **{levels['swing_high_20']:,.3f}**。",
            "guard": f"若以 **{stop_ref:,.3f}** 作防守參考，現價估算潛在風險回報比約 **{rr_ratio:.2f} : 1**。",
        },
        {
            "scenario": "情境 C｜跌穿防守劇本（避險風控）",
            "trigger": f"放量陰燭跌穿陽燭支撐位 **{levels['yang_support_price']:,.3f}** 或 20 日低位 **{levels['swing_low_20']:,.3f}**。",
            "target": "代表近期主力買盤防線失守，走勢會進一步趨向偏淡，下方空間將重新打開。",
            "guard": f"日均真實波幅 ATR 約 **{atr_pct:.1%}**（{'高波動' if atr_pct >= 0.04 else ('中波動' if atr_pct >= 0.02 else '低波動')}），失守關鍵位時宜嚴守風險管理、切忌逆勢盲目溝貨。",
        },
    ]

    return {
        "score": total_score,
        "direction": direction,
        "tone": tone,
        "summary": outlook_summary,
        "ml_note": ml_note,
        "regime_label": regime_label,
        "regime_note": regime_note,
        "resonance_label": resonance_label,
        "resonance_note": resonance_note,
        "atr": atr,
        "atr_pct": atr_pct,
        "rr_ratio": rr_ratio,
        "dimensions": pd.DataFrame(dimensions),
        "price_ladder": price_ladder,
        "playbook": playbook,
        "latest_candle": last_c,
        "weekly": weekly,
        "rel_hsi": rel_hsi,
    }
