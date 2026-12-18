"""
modules/tab_compass.py - Trend Compass Gauge, 7-Dimension Radar Chart,
Multi-Timeframe Resonance, HSI Relative Strength, Playbook, and Key Price Ladder.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.data_loader import load_news_cached
from modules.valuation_forecast import (
    compute_advanced_indicators,
    estimate_price_range,
    fetch_fundamentals,
)


def _interpolate_color(t: float) -> str:
    """Smoothly interpolate RGB color along Red -> Orange -> Yellow -> Light Green -> Green (t in [0, 1])."""
    stops = [
        (0.00, (211, 47, 47)),    # Deep Red (-100)
        (0.25, (244, 81, 30)),    # Orange-Red (-50)
        (0.50, (251, 192, 45)),   # Warm Yellow (0)
        (0.75, (102, 187, 106)),  # Light Green (+50)
        (1.00, (0, 200, 83)),     # Vivid Green (+100)
    ]
    t = max(0.0, min(1.0, t))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            ratio = (t - t0) / max(t1 - t0, 1e-9)
            r = int(round(c0[0] + (c1[0] - c0[0]) * ratio))
            g = int(round(c0[1] + (c1[1] - c0[1]) * ratio))
            b = int(round(c0[2] + (c1[2] - c0[2]) * ratio))
            return f"rgb({r},{g},{b})"
    return "rgb(0,200,83)"


def _build_gradient_steps(n_steps: int = 40) -> list[dict[str, Any]]:
    """Build smooth multi-step gradient bands from -100 (Red) to +100 (Green)."""
    steps = []
    span = 200.0 / n_steps
    for i in range(n_steps):
        lo = -100.0 + i * span
        hi = lo + span
        mid_t = (i + 0.5) / n_steps
        steps.append({"range": [lo, hi], "color": _interpolate_color(mid_t)})
    return steps


def render_tab_compass(
    ticker: str,
    stock_name: str,
    df: pd.DataFrame,
    levels: dict[str, Any],
    outlook: dict[str, Any],
    weekly_info: dict[str, Any],
    rel_hsi: dict[str, Any],
    ml_prob: float | None = None,
    use_av: bool = False,
    use_hkex: bool = True,
) -> None:
    """Render the Trend Compass, Price Range Estimator, Fundamentals, and Playbook tab."""
    st.subheader(f"🧭 {ticker}（{stock_name}）走勢趨向羅盤、全維度分析與上下波幅估算")

    # Compute fundamentals, 5 advanced technical indicators, and cached news sentiment
    fundamentals = fetch_fundamentals(ticker)
    adv_ind = compute_advanced_indicators(df)
    news_df = load_news_cached(ticker, stock_name, use_av=use_av, use_hkex=use_hkex)
    news_sent = float(news_df["sentiment"].mean()) if (not news_df.empty and "sentiment" in news_df.columns) else None

    # --- Section 0: Statistical Upside & Downside Price Range Estimator ---
    with st.container(border=True):
        h_left, h_right = st.columns([2, 2], vertical_alignment="bottom")
        with h_left:
            st.markdown("**🎯 綜合上下幅度與目標價格區間估算（結合技術＋進階指標＋籌碼＋新聞＋估值）**")
        with h_right:
            est_label = st.segmented_control(
                "估算時間範圍",
                ["未來 1 日", "未來 5 日", "未來 10 日", "未來 20 日"],
                default="未來 5 日",
                key="price_est_horizon",
            ) or "未來 5 日"
        h_days = {"未來 1 日": 1, "未來 5 日": 5, "未來 10 日": 10, "未來 20 日": 20}[est_label]

        est = estimate_price_range(
            df=df,
            levels=levels,
            outlook=outlook,
            adv_ind=adv_ind,
            fundamentals=fundamentals,
            news_sentiment=news_sent,
            horizon_days=h_days,
            ml_prob=ml_prob,
        )

        p1, p2, p3, p4 = st.columns(4)
        p1.metric(
            "🔺 估算上升目標價範圍",
            f"{est['up_mod_price']:,.3f} ~ {est['up_opt_price']:,.3f}",
            f"+{est['up_mod_pct']:.1%} ~ +{est['up_opt_pct']:.1%}",
            border=True,
        )
        p2.metric(
            "📍 預期基準中軸價",
            f"{est['mid_price']:,.3f}",
            f"相對現價 {est['drift_pct']:+.2%}",
            border=True,
        )
        p3.metric(
            "🔻 估算下降風險價範圍",
            f"{est['dn_mod_price']:,.3f} ~ {est['dn_ext_price']:,.3f}",
            f"-{est['dn_mod_pct']:.1%} ~ -{est['dn_ext_pct']:.1%}",
            border=True,
        )
        p4.metric(
            "⚖️ 估算潛在風險回報比",
            f"{est['rr_est']:.2f} : 1",
            "上行空間較佳" if est["rr_est"] >= 1.25 else ("下行風險偏大" if est["rr_est"] <= 0.8 else "上下空間相若"),
            border=True,
        )

        # Fixed, non-draggable horizontal Price Range Band Chart with generous margins
        band_fig = go.Figure()
        band_fig.add_trace(
            go.Scatter(
                x=[est["dn_ext_price"], est["dn_mod_price"], est["current_price"]],
                y=[0, 0, 0],
                mode="lines",
                line=dict(color="#ef5350", width=10),
                name="估算下降區間",
                hoverinfo="skip",
            )
        )
        band_fig.add_trace(
            go.Scatter(
                x=[est["current_price"], est["up_mod_price"], est["up_opt_price"]],
                y=[0, 0, 0],
                mode="lines",
                line=dict(color="#00c853", width=10),
                name="估算上升區間",
                hoverinfo="skip",
            )
        )
        pts_x = [
            est["dn_ext_price"],
            est["dn_mod_price"],
            est["current_price"],
            est["up_mod_price"],
            est["up_opt_price"],
        ]
        pts_txt = [
            f"極端下限<br>{est['dn_ext_price']:.2f} (-{est['dn_ext_pct']:.1%})",
            f"正常回調<br>{est['dn_mod_price']:.2f} (-{est['dn_mod_pct']:.1%})",
            f"現價<br>{est['current_price']:.2f}",
            f"溫和升幅<br>{est['up_mod_price']:.2f} (+{est['up_mod_pct']:.1%})",
            f"樂觀上限<br>{est['up_opt_price']:.2f} (+{est['up_opt_pct']:.1%})",
        ]
        pts_col = ["#d32f2f", "#f97316", "#38bdf8", "#4ade80", "#00c853"]
        band_fig.add_trace(
            go.Scatter(
                x=pts_x,
                y=[0, 0, 0, 0, 0],
                mode="markers+text",
                marker=dict(size=[12, 13, 16, 13, 12], color=pts_col, line=dict(color="white", width=1.5)),
                text=pts_txt,
                textfont=dict(size=12),
                textposition=["bottom center", "top center", "bottom center", "top center", "bottom center"],
                showlegend=False,
                cliponaxis=False,
            )
        )
        x_span = max(est["up_opt_price"] - est["dn_ext_price"], est["current_price"] * 0.05)
        x_pad = x_span * 0.14
        band_fig.update_layout(
            height=230,
            dragmode=False,
            margin=dict(l=30, r=30, t=42, b=42),
            yaxis=dict(visible=False, range=[-1.25, 1.25], fixedrange=True),
            xaxis=dict(
                title="價格 (HKD / 交易貨幣)",
                range=[est["dn_ext_price"] - x_pad, est["up_opt_price"] + x_pad],
                fixedrange=True,
                showgrid=True,
                gridcolor="rgba(148,163,184,0.15)",
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        )
        st.plotly_chart(
            band_fig,
            width="stretch",
            config={"staticPlot": True, "displayModeBar": False},
            alt=f"{ticker} {est_label} 估算下降與上升價格區間圖，現價 {est['current_price']:.2f}",
        )
        st.caption("估算依據：" + " ｜ ".join(est["basis_notes"]) + "。（統計推算僅供研究參考，不構成投資建議）")

    g_col, r_col = st.columns([1, 1])
    with g_col:
        with st.container(border=True):
            st.markdown("**一、多空風向儀表盤（-100 極淡紅 ⟶ 黃中性 ⟶ +100 極多綠）**")
            score_val = float(outlook["score"])
            score_t = (score_val + 100.0) / 200.0
            active_color = _interpolate_color(score_t)
            gauge_fig = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=score_val,
                    delta={
                        "reference": 0,
                        "increasing": {"color": "#00c853"},
                        "decreasing": {"color": "#d32f2f"},
                    },
                    number={"suffix": " 分", "font": {"size": 34, "color": active_color}},
                    title={"text": outlook["direction"], "font": {"size": 16}},
                    gauge={
                        "axis": {"range": [-100, 100], "tickwidth": 1},
                        "bar": {"color": "rgba(255,255,255,0.22)", "thickness": 0.22},
                        "steps": _build_gradient_steps(40),
                        "threshold": {
                            "line": {"color": "white", "width": 4},
                            "thickness": 0.9,
                            "value": score_val,
                        },
                    },
                )
            )
            gauge_fig.update_layout(height=310, margin=dict(l=20, r=20, t=45, b=10))
            st.plotly_chart(
                gauge_fig,
                width="stretch",
                alt=f"{ticker} 多空走勢風向儀表盤，目前評分 {outlook['score']:+d} 分，判定為{outlook['direction']}",
            )

    with r_col:
        with st.container(border=True):
            st.markdown("**二、七大技術維度強弱雷達圖（0＝極淡，50＝中性，100＝極多）**")
            dim_df = outlook["dimensions"]
            radar_cats = dim_df["指標"].tolist()
            radar_vals = dim_df["多頭強度(0-100)"].tolist()
            radar_cats_closed = radar_cats + [radar_cats[0]]
            radar_vals_closed = radar_vals + [radar_vals[0]]

            radar_fig = go.Figure()
            radar_fig.add_trace(
                go.Scatterpolar(
                    r=[50] * len(radar_cats_closed),
                    theta=radar_cats_closed,
                    mode="lines",
                    line=dict(color="rgba(180,180,180,0.5)", dash="dash"),
                    name="中性基準 (50)",
                )
            )
            radar_fig.add_trace(
                go.Scatterpolar(
                    r=radar_vals_closed,
                    theta=radar_cats_closed,
                    fill="toself",
                    fillcolor="rgba(231,76,60,0.28)",
                    line=dict(color="#e74c3c", width=2),
                    name=f"{ticker} 技術強度",
                )
            )
            radar_fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                height=310,
                margin=dict(l=35, r=35, t=30, b=20),
                showlegend=False,
            )
            st.plotly_chart(
                radar_fig,
                width="stretch",
                alt=f"{ticker} 七大技術分析維度多頭強度雷達圖，顯示各指標相對 50 中性線的強弱",
            )

    with st.container(border=True):
        st.markdown("**三、多維度環境確認（日週共振 · 趨勢強度 ADX · 跑贏／跑輸恒指）**")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric(
                "日線 + 週線共振",
                outlook["resonance_label"].split("（")[0],
                f"週線評分 {weekly_info['score']:+d}" if weekly_info["available"] else "新股週線不足",
                border=True,
            )
            st.caption(outlook["resonance_note"] or weekly_info["summary"])
        with m2:
            st.metric(
                "市況屬性（ADX 趨勢強度）",
                outlook["regime_label"].split("（")[0],
                f"日均波幅 ATR {outlook['atr_pct']:.1%}",
                border=True,
            )
            st.caption(outlook["regime_note"])
        with m3:
            if rel_hsi.get("available"):
                st.metric(
                    "對比恒生指數 (^HSI)",
                    rel_hsi["label"].split("（")[0],
                    f"5日超額 {rel_hsi['alpha_5']:+.2%}",
                    border=True,
                )
                st.caption(rel_hsi["note"])
            else:
                st.metric("對比恒生指數 (^HSI)", "暫無對比", "數據載入中或不足", border=True)
                st.caption(rel_hsi.get("note", ""))

    with st.container(border=True):
        st.markdown("**四、三大情境走勢推演與部署參考（研究用途，非投資建議）**")
        p_cols = st.columns(3)
        for col_box, item in zip(p_cols, outlook["playbook"]):
            with col_box:
                with st.container(border=True):
                    st.markdown(f"**{item['scenario']}**")
                    st.markdown(f"- **觸發條件**：{item['trigger']}")
                    st.markdown(f"- **目標／走勢**：{item['target']}")
                    st.markdown(f"- **防守／風控**：{item['guard']}")

    with st.container(border=True):
        st.markdown("**五、關鍵價位地圖（由高至低排列：阻力位 · 主力籌碼峰 POC · 支撐位 · 防守線）**")
        st.dataframe(
            outlook["price_ladder"],
            width="stretch",
            hide_index=True,
            alt=f"{ticker} 關鍵阻力、主力籌碼峰 POC、現價與支撐價位階梯表",
        )

    # --- Section 6: Fundamentals, Analyst Consensus & 5 Advanced Technical Indicators ---
    with st.container(border=True):
        st.markdown("**六、全維度補充：基本面估值 · 機構目標價 · 五大進階技術指標 · 新聞情感**")

        if fundamentals.get("available"):
            def _fnum(v: float, fmt: str = ".2f", suffix: str = "") -> str:
                return f"{format(v, fmt)}{suffix}" if pd.notna(v) else "N/A"

            mcap = fundamentals.get("market_cap", np.nan)
            mcap_str = (
                f"{mcap / 1e8:,.1f} 億"
                if pd.notna(mcap) and mcap >= 1e8
                else _fnum(mcap, ",.0f")
            )
            div_y = fundamentals.get("div_yield", np.nan)
            div_str = (
                f"{div_y * 100:.2f}%"
                if pd.notna(div_y) and div_y < 0.5
                else _fnum(div_y, ".2f", "%")
            )
            t_mean = fundamentals.get("target_mean", np.nan)
            t_hi = fundamentals.get("target_high", np.nan)
            t_lo = fundamentals.get("target_low", np.nan)
            c_now = float(df["Close"].iloc[-1])

            f1, f2, f3, f4, f5 = st.columns(5)
            f1.metric("市盈率 PE / 預測 PE", _fnum(fundamentals["pe"], ".1f"), f"預測 {_fnum(fundamentals['forward_pe'], '.1f')}", border=True)
            f2.metric("市帳率 PB / 股息率", _fnum(fundamentals["pb"], ".2f"), f"股息 {div_str}", border=True)
            f3.metric("總市值 / 行業", mcap_str, fundamentals.get("sector") or "港股上市", border=True)
            f4.metric(
                "機構分析師目標價",
                _fnum(t_mean, ",.2f") if pd.notna(t_mean) else "暫無覆蓋",
                f"距現價 {(t_mean/c_now - 1):+.1%}" if (pd.notna(t_mean) and c_now > 0) else f"區間 {_fnum(t_lo, '.1f')}–{_fnum(t_hi, '.1f')}",
                border=True,
            )
            f5.metric(
                "新聞標題情感均值",
                f"{news_sent:+.2f}" if news_sent is not None else "暫無新聞",
                f"共 {len(news_df)} 則近期報道" if not news_df.empty else "僅供參考",
                border=True,
            )

        if not adv_ind["table"].empty:
            st.markdown(f"**五大進階技術指標（額外多空淨分：`{adv_ind['adv_score']:+d} / 25`）**")
            st.dataframe(
                adv_ind["table"],
                width="stretch",
                hide_index=True,
                alt=f"{ticker} MFI 資金流、CCI、Williams %R、一目雲帶與 Parabolic SAR 指標表",
            )
