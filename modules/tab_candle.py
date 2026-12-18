"""
modules/tab_candle.py - Yin/Yang candle position analysis, latest candle anatomy,
indicator scoring breakdown, and 15-day candlestick log.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def render_tab_candle(
    ticker: str,
    stock_name: str,
    last_close: float,
    candles: pd.DataFrame,
    levels: dict[str, Any],
    outlook: dict[str, Any],
) -> None:
    """Render the Yin/Yang candlestick anatomy and indicator breakdown tab."""
    st.subheader(f"🕯️ {ticker}（{stock_name}）陰燭位與陽燭位分析")

    latest_c = outlook["latest_candle"]
    yang_dist = (levels["yang_support_price"] / last_close - 1) * 100
    yin_dist = (levels["yin_resist_price"] / last_close - 1) * 100

    with st.container(border=True):
        st.markdown("**一、關鍵陽燭支撐位 vs 陰燭阻力位（近 60 個交易日主力區間）**")
        y1, y2, y3, y4 = st.columns(4)
        y1.metric(
            "關鍵陽燭支撐位（買盤成本底）",
            f"{levels['yang_support_price']:,.3f}",
            f"距現價 {yang_dist:+.2f}%",
            border=True,
        )
        y2.metric(
            "關鍵陰燭阻力位（蟹貨沽壓頂）",
            f"{levels['yin_resist_price']:,.3f}",
            f"距現價 {yin_dist:+.2f}%",
            border=True,
        )
        y3.metric(
            "近 10 日陽燭 / 陰燭比例",
            f"{levels['yang_10']} 陽 / {levels['yin_10']} 陰",
            levels["streak_label"],
            border=True,
        )
        y4.metric(
            "20 日波幅區間（低 ～ 高）",
            f"{levels['swing_low_20']:,.2f} ~ {levels['swing_high_20']:,.2f}",
            f"近 20 日 {levels['yang_20']}陽 {levels['yin_20']}陰",
            border=True,
        )

        e1, e2 = st.columns(2)
        with e1:
            st.markdown(
                f"- **陽燭位解說（{levels['yang_support_date']} 強陽起漲位）**："
                f"陽燭實體底部在 **{levels['yang_support_price']:.3f}**（當日低位 {levels['yang_support_low']:.3f}）。"
                "此位置代表近期放量買盤進場的防守線，股價回落到此區若縮量企穩，通常反映承接力仍在；"
                "若放量陰燭跌穿，代表該批多頭轉盈為虧，容易引發止蝕沽壓。"
            )
        with e2:
            st.markdown(
                f"- **陰燭位解說（{levels['yin_resist_date']} 強陰起跌位）**："
                f"陰燭實體頂部在 **{levels['yin_resist_price']:.3f}**（當日高位 {levels['yin_resist_high']:.3f}）。"
                "此位置代表近期大額沽壓開始湧現的蟹貨區，股價反彈逼近此位時容易遇上解套盤回吐；"
                "唯有以放量陽燭收市企穩此位之上，走勢才算真正突破轉強。"
            )

    with st.container(border=True):
        st.markdown("**二、最新一支陰陽燭結構解剖**")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("形態判定", latest_c["candle_type"], latest_c["pattern"][:18], border=True)
        a2.metric("燭身實體佔比", f"{latest_c['body_ratio']:.0%}", f"實體漲跌幅 {latest_c['body_pct']:.2%}", border=True)
        a3.metric("上影線 / 下影線佔比", f"{latest_c['upper_ratio']:.0%} / {latest_c['lower_ratio']:.0%}", "影線反映即市角力", border=True)
        a4.metric(
            "今日量比（相對 20 日均量）",
            f"{latest_c['vol_ratio']:.2f}x",
            "放量" if latest_c["vol_ratio"] >= 1.25 else ("縮量" if latest_c["vol_ratio"] <= 0.75 else "平穩"),
            border=True,
        )

        anatomy_notes = []
        if latest_c["upper_ratio"] >= 0.45:
            anatomy_notes.append("今日**上影線偏長**，反映即市高追遇上明顯沽壓，上方阻力不容忽視。")
        if latest_c["lower_ratio"] >= 0.45:
            anatomy_notes.append("今日**下影線偏長**，反映低位有資金承接托價，下方買盤護盤意願較強。")
        if latest_c["body_ratio"] >= 0.65:
            if latest_c["polarity"] == 1:
                anatomy_notes.append("今日為**實體飽滿的強勢陽燭**，買方由開市控制到收市，短線慣性偏強。")
            elif latest_c["polarity"] == -1:
                anatomy_notes.append("今日為**實體飽滿的強勢陰燭**，賣方主導全日走勢，短線需防延續回調。")
        if not anatomy_notes:
            anatomy_notes.append("今日燭身與上下影線比例相對均衡，屬正常震盪消化走勢。")
        st.markdown(" ".join(anatomy_notes))

    with st.container(border=True):
        st.markdown("**三、各項股票圖表指標評分與走勢趨向解說**")
        dim_df = outlook["dimensions"]
        left_d, right_d = st.columns([3, 2])
        with left_d:
            st.dataframe(
                dim_df[["指標", "狀態", "分數", "解說"]],
                width="stretch",
                hide_index=True,
                alt=f"{ticker} 七大技術分析維度評分與解說表",
            )
        with right_d:
            st.markdown("**各維度多空力道分佈（正數＝偏升，負數＝偏跌）**")
            score_chart_df = dim_df.set_index("指標")[["分數"]]
            st.bar_chart(
                score_chart_df,
                horizontal=True,
                alt=f"{ticker} 各技術指標多空評分長條圖，綜合得分 {outlook['score']:+d}",
            )

    with st.container(border=True):
        st.markdown("**四、近 15 個交易日陰陽燭與形態訊號紀錄**")
        recent_log = candles.tail(15).iloc[::-1].copy()
        recent_log.index = recent_log.index.strftime("%Y-%m-%d")
        display_log = pd.DataFrame({
            "日期": recent_log.index,
            "類型": recent_log["candle_type"],
            "開市": recent_log["Open"].round(3),
            "最高": recent_log["High"].round(3),
            "最低": recent_log["Low"].round(3),
            "收市": recent_log["Close"].round(3),
            "實體幅度": recent_log["body_pct"].map(lambda x: f"{x:.2%}"),
            "量比": recent_log["vol_ratio"].map(lambda x: f"{x:.2f}x"),
            "形態解讀": recent_log["pattern"],
        })
        st.dataframe(
            display_log,
            width="stretch",
            hide_index=True,
            alt=f"{ticker} 近 15 個交易日陰陽燭開高低收與形態明細表",
        )
