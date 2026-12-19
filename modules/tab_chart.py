"""
modules/tab_chart.py - Interactive multi-panel Candlestick chart with Yin/Yang key levels,
Volume Profile POC, pattern signals, and selectable indicator subplots.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


def render_tab_chart(
    ticker: str,
    stock_name: str,
    df: pd.DataFrame,
    candles: pd.DataFrame,
    levels: dict[str, Any],
    outlook: dict[str, Any],
    has_ml: bool,
    te: pd.DataFrame,
    prob: np.ndarray,
) -> None:
    """Render the interactive multi-indicator candlestick chart tab."""
    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 3], vertical_alignment="bottom")
    with ctrl1:
        view_range = st.segmented_control(
            "圖表顯示區間",
            ["近 3 個月", "近 6 個月", "近 1 年", "全部"],
            default="近 6 個月",
            key="chart_view_range",
        ) or "近 6 個月"
    with ctrl2:
        color_scheme = st.segmented_control(
            "陰陽燭配色習慣",
            ["綠升紅跌（國際）", "紅升綠跌（港股傳統）"],
            default="綠升紅跌（國際）",
            key="candle_color_scheme_v2",
        ) or "綠升紅跌（國際）"
    with ctrl3:
        sub_panels = st.pills(
            "附圖技術指標",
            ["成交量", "MACD", "RSI(14)", "KDJ", "ML 預測機率"],
            selection_mode="multi",
            default=["成交量", "MACD", "RSI(14)"],
            key="chart_sub_panels",
        )

    range_bars = {"近 3 個月": 65, "近 6 個月": 130, "近 1 年": 252, "全部": len(df)}
    view_n = range_bars.get(view_range, 130)
    df_v = df.tail(view_n)
    c_v = candles.tail(view_n)

    if color_scheme.startswith("紅升"):
        yang_color, yin_color = "#ef5350", "#26a69a"
    else:
        yang_color, yin_color = "#26a69a", "#ef5350"

    active_panels = [p_name for p_name in sub_panels if p_name != "ML 預測機率" or has_ml]
    n_rows = 1 + len(active_panels)
    row_heights = [0.52] + [0.48 / len(active_panels)] * len(active_panels) if active_panels else [1.0]
    titles = [f"{ticker}（{stock_name}）陰陽燭、均線與關鍵陰陽燭位"] + active_panels

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        row_heights=row_heights,
        vertical_spacing=0.04,
        subplot_titles=titles,
    )

    fig.add_trace(
        go.Candlestick(
            x=df_v.index,
            open=df_v["Open"],
            high=df_v["High"],
            low=df_v["Low"],
            close=df_v["Close"],
            name="陰陽燭",
            increasing_line_color=yang_color,
            increasing_fillcolor=yang_color,
            decreasing_line_color=yin_color,
            decreasing_fillcolor=yin_color,
        ),
        row=1,
        col=1,
    )

    for col, name, color in [
        ("MA5", "MA5", "#f39c12"),
        ("MA20", "MA20", "#3498db"),
        ("MA60", "MA60", "#9b59b6"),
    ]:
        fig.add_trace(
            go.Scatter(x=df_v.index, y=df_v[col], name=name, line=dict(width=1.2, color=color)),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=df_v.index, y=df_v["BB_up"], name="布林上軌",
            showlegend=False, line=dict(width=0.7, color="rgba(180,180,180,0.6)", dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df_v.index, y=df_v["BB_low"], name="布林下軌",
            fill="tonexty", fillcolor="rgba(150,150,150,0.08)",
            line=dict(width=0.7, color="rgba(180,180,180,0.6)", dash="dot"),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_hline(
        y=levels["yang_support_price"],
        line_dash="dash",
        line_color=yang_color,
        line_width=1.3,
        annotation_text=f"陽燭支撐位 {levels['yang_support_price']:.3f} ({levels['yang_support_date']})",
        annotation_position="bottom left",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=levels["yin_resist_price"],
        line_dash="dash",
        line_color=yin_color,
        line_width=1.3,
        annotation_text=f"陰燭阻力位 {levels['yin_resist_price']:.3f} ({levels['yin_resist_date']})",
        annotation_position="top left",
        row=1,
        col=1,
    )
    if pd.notna(levels.get("poc_price")):
        fig.add_hline(
            y=levels["poc_price"],
            line_dash="dot",
            line_color="#f1c40f",
            line_width=1.4,
            annotation_text=f"籌碼峰 POC {levels['poc_price']:.3f}",
            annotation_position="top right",
            row=1,
            col=1,
        )

    bull_sig = c_v[c_v["signal_score"] >= 2]
    bear_sig = c_v[c_v["signal_score"] <= -2]
    if not bull_sig.empty:
        fig.add_trace(
            go.Scatter(
                x=bull_sig.index,
                y=bull_sig["Low"] * 0.985,
                mode="markers",
                name="轉強陽燭訊號 (▲)",
                text=bull_sig["pattern"],
                hovertemplate="%{x|%Y-%m-%d}<br>轉強訊號：%{text}<extra></extra>",
                marker=dict(symbol="triangle-up", size=10, color=yang_color),
            ),
            row=1,
            col=1,
        )
    if not bear_sig.empty:
        fig.add_trace(
            go.Scatter(
                x=bear_sig.index,
                y=bear_sig["High"] * 1.015,
                mode="markers",
                name="轉弱陰燭訊號 (▼)",
                text=bear_sig["pattern"],
                hovertemplate="%{x|%Y-%m-%d}<br>轉弱訊號：%{text}<extra></extra>",
                marker=dict(symbol="triangle-down", size=10, color=yin_color),
            ),
            row=1,
            col=1,
        )

    for idx_panel, panel_name in enumerate(active_panels, start=2):
        if panel_name == "成交量":
            bar_colors = [
                yang_color if cl >= op else yin_color
                for op, cl in zip(df_v["Open"], df_v["Close"])
            ]
            fig.add_trace(
                go.Bar(x=df_v.index, y=df_v["Volume"], name="成交量", marker_color=bar_colors, showlegend=False),
                row=idx_panel, col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=df_v.index, y=df_v["VOL_MA20"], name="20日均量",
                    line=dict(color="#f1c40f", width=1), showlegend=False,
                ),
                row=idx_panel, col=1,
            )
        elif panel_name == "MACD":
            hist_colors = [yang_color if v >= 0 else yin_color for v in df_v["MACD_hist"].fillna(0)]
            fig.add_trace(
                go.Bar(x=df_v.index, y=df_v["MACD_hist"], name="MACD 柱", marker_color=hist_colors, showlegend=False),
                row=idx_panel, col=1,
            )
            fig.add_trace(
                go.Scatter(x=df_v.index, y=df_v["MACD"], name="MACD (DIF)", line=dict(color="#3498db", width=1.3)),
                row=idx_panel, col=1,
            )
            fig.add_trace(
                go.Scatter(x=df_v.index, y=df_v["MACD_signal"], name="訊號線 (DEA)", line=dict(color="#f39c12", width=1.3)),
                row=idx_panel, col=1,
            )
            fig.add_hline(y=0, line_dash="dot", line_color="gray", row=idx_panel, col=1)
        elif panel_name == "RSI(14)":
            fig.add_trace(
                go.Scatter(x=df_v.index, y=df_v["RSI14"], name="RSI(14)", line=dict(color="#e67e22", width=1.5)),
                row=idx_panel, col=1,
            )
            fig.add_hline(y=70, line_dash="dash", line_color="rgba(231,76,60,0.6)", row=idx_panel, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="rgba(46,204,113,0.6)", row=idx_panel, col=1)
            fig.add_hline(y=50, line_dash="dot", line_color="gray", row=idx_panel, col=1)
        elif panel_name == "KDJ":
            fig.add_trace(
                go.Scatter(x=df_v.index, y=df_v["K"], name="K 線", line=dict(color="#3498db", width=1.2)),
                row=idx_panel, col=1,
            )
            fig.add_trace(
                go.Scatter(x=df_v.index, y=df_v["D"], name="D 線", line=dict(color="#f39c12", width=1.2)),
                row=idx_panel, col=1,
            )
            fig.add_trace(
                go.Scatter(x=df_v.index, y=df_v["J"], name="J 線", line=dict(color="#9b59b6", width=1.2, dash="dot")),
                row=idx_panel, col=1,
            )
            fig.add_hline(y=80, line_dash="dash", line_color="rgba(231,76,60,0.5)", row=idx_panel, col=1)
            fig.add_hline(y=20, line_dash="dash", line_color="rgba(46,204,113,0.5)", row=idx_panel, col=1)
        elif panel_name == "ML 預測機率" and has_ml:
            te_v = te[te.index >= df_v.index[0]]
            if not te_v.empty:
                prob_s = pd.Series(prob, index=te.index).loc[te_v.index]
                fig.add_trace(
                    go.Scatter(x=prob_s.index, y=prob_s.values, name="ML 上升機率", line=dict(color="#e74c3c", width=1.8)),
                    row=idx_panel, col=1,
                )
            fig.add_hline(y=0.5, line_dash="dash", line_color="gray", row=idx_panel, col=1)

    chart_height = 520 + 150 * len(active_panels)
    fig.update_layout(
        height=chart_height,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(
        fig,
        width="stretch",
        alt=f"{ticker} {view_range} 陰陽燭走勢與技術指標圖表，目前走勢{outlook['direction']}",
    )
    st.caption(
        "圖表說明：▲ 代表強烈陽燭／見底轉強訊號，▼ 代表強烈陰燭／見頂轉弱訊號；"
        "水平虛線分別標示近 60 日「陽燭起漲支撐位」、「陰燭起跌阻力位」與黃色「主力籌碼峰 POC」。"
    )
