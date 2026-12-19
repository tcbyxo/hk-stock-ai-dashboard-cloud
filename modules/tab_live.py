"""
modules/tab_live.py - Free live quote, HK indices ticker bar, intraday VWAP chart,
and clickable live watchlist board using Streamlit fragments.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from live_quote import (
    analyze_intraday_bias,
    fetch_hk_indices_live,
    fetch_intraday_bars,
    fetch_live_quote,
    fetch_watchlist_live,
)
from modules.data_loader import WATCHLIST


def render_tab_live(ticker: str, stock_name: str) -> None:
    """Render the live quote and intraday chart tab."""
    st.subheader(f"⚡ {ticker}（{stock_name}）免費即市報價與分時走勢")
    st.caption(
        "主報價來源：騰訊財經免費接口（免費免 Key，近即時更新）；"
        "即市分時 K 線來源：Yahoo Finance（港股分時圖或有約 15 分鐘延遲）。"
    )

    lc1, lc2, lc3, lc4 = st.columns([2, 2, 2, 1], vertical_alignment="bottom")
    with lc1:
        refresh_label = st.segmented_control(
            "自動定時刷新（局部更新，不重跑模型）",
            ["關閉（手動）", "15 秒", "30 秒", "60 秒"],
            default="15 秒",
            key="live_refresh_interval",
        ) or "15 秒"
    with lc2:
        intraday_tf = st.segmented_control(
            "即市分時週期",
            ["1m", "5m", "15m", "60m"],
            default="5m",
            key="live_intraday_tf",
        ) or "5m"
    with lc3:
        live_color_scheme = st.segmented_control(
            "分時燭配色",
            ["綠升紅跌（國際）", "紅升綠跌（港股）"],
            default="綠升紅跌（國際）",
            key="live_candle_color_v2",
        ) or "綠升紅跌（國際）"
    with lc4:
        st.button("立即更新", type="primary", width="stretch")

    refresh_map = {"關閉（手動）": None, "15 秒": "15s", "30 秒": "30s", "60 秒": "60s"}
    run_every_val = refresh_map.get(refresh_label)

    @st.fragment(run_every=run_every_val)
    def _render_live_market_panel() -> None:
        # 1. Major HK Indices Live Ticker Bar
        indices = fetch_hk_indices_live()
        if indices:
            with st.container(border=True):
                st.markdown("**港股大市即時指數**")
                idx_cols = st.columns(len(indices))
                for col_i, idx_q in zip(idx_cols, indices):
                    col_i.metric(
                        idx_q["display_name"],
                        f"{idx_q['price']:,.2f}",
                        f"{idx_q['change']:+.2f} ({idx_q['change_pct']:+.2f}%)",
                        border=True,
                    )

        # 2. Current Stock Live Quote Card
        q = fetch_live_quote(ticker)
        if q.get("error"):
            st.warning(q["error"])
        else:
            with st.container(border=True):
                st.markdown(
                    f"**個股即市報價：{ticker}（{q.get('name') or stock_name}）** · "
                    f"來源：{q.get('source', '')} · 報價時間：`{q.get('quote_time', '-')}` · "
                    f"刷新於 `{q.get('fetched_at', '-')}`"
                )
                q1, q2, q3, q4, q5 = st.columns(5)
                q1.metric("即市現價", f"{q['price']:,.3f}", f"{q['change']:+.3f} ({q['change_pct']:+.2f}%)", border=True)
                q2.metric("今開 / 昨收", f"{q['open']:,.3f}", f"昨收 {q['prev_close']:,.3f}", border=True)
                q3.metric("即市最高 / 最低", f"{q['high']:,.3f}", f"低 {q['low']:,.3f}", border=True)
                vol_str = (
                    f"{q['volume']/1e6:.2f}M"
                    if pd.notna(q["volume"]) and q["volume"] >= 1e6
                    else (f"{q['volume']:,.0f}" if pd.notna(q["volume"]) else "N/A")
                )
                turn_str = (
                    f"成交額 {q['turnover']/1e8:.2f}億"
                    if pd.notna(q.get("turnover")) and q.get("turnover", 0) >= 1e8
                    else "即市成交"
                )
                q4.metric("即市成交量", vol_str, turn_str, border=True)
                day_rng = max(q["high"] - q["low"], 1e-9)
                day_pos = (q["price"] - q["low"]) / day_rng * 100
                q5.metric(
                    "日內波幅位置",
                    f"{day_pos:.0f}%",
                    "貼近高位" if day_pos >= 75 else ("貼近低位" if day_pos <= 25 else "區間中段"),
                    border=True,
                )

        # 3. Intraday Candlestick Chart + VWAP + EMA9/21 + Intraday Bias
        intra_df = fetch_intraday_bars(ticker, interval=intraday_tf)
        intra_bias = analyze_intraday_bias(intra_df, q)
        intra_alert = getattr(st, intra_bias["tone"], st.info)
        intra_alert(intra_bias["summary"], title=f"即市分時趨向（{intraday_tf}）：{intra_bias['bias']}")

        if not intra_df.empty:
            if live_color_scheme.startswith("紅升"):
                l_yang, l_yin = "#ef5350", "#26a69a"
            else:
                l_yang, l_yin = "#26a69a", "#ef5350"

            intra_fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                row_heights=[0.74, 0.26],
                vertical_spacing=0.05,
                subplot_titles=[f"{ticker} 即市 {intraday_tf} 陰陽燭 ＋ VWAP 分時均價線", "分時成交量"],
            )
            intra_fig.add_trace(
                go.Candlestick(
                    x=intra_df.index,
                    open=intra_df["Open"],
                    high=intra_df["High"],
                    low=intra_df["Low"],
                    close=intra_df["Close"],
                    name="分時陰陽燭",
                    increasing_line_color=l_yang,
                    increasing_fillcolor=l_yang,
                    decreasing_line_color=l_yin,
                    decreasing_fillcolor=l_yin,
                ),
                row=1,
                col=1,
            )
            intra_fig.add_trace(
                go.Scatter(
                    x=intra_df.index, y=intra_df["VWAP"], name="VWAP 即市均價",
                    line=dict(color="#f1c40f", width=2),
                ),
                row=1,
                col=1,
            )
            intra_fig.add_trace(
                go.Scatter(
                    x=intra_df.index, y=intra_df["EMA9"], name="EMA9",
                    line=dict(color="#3498db", width=1.1),
                ),
                row=1,
                col=1,
            )
            intra_fig.add_trace(
                go.Scatter(
                    x=intra_df.index, y=intra_df["EMA21"], name="EMA21",
                    line=dict(color="#9b59b6", width=1.1, dash="dot"),
                ),
                row=1,
                col=1,
            )
            if "orb_high" in intra_bias and "orb_low" in intra_bias:
                intra_fig.add_hline(
                    y=intra_bias["orb_high"], line_dash="dash", line_color="rgba(239,83,80,0.65)",
                    annotation_text=f"開市高 {intra_bias['orb_high']:.3f}",
                    annotation_position="top left", row=1, col=1,
                )
                intra_fig.add_hline(
                    y=intra_bias["orb_low"], line_dash="dash", line_color="rgba(38,166,154,0.65)",
                    annotation_text=f"開市低 {intra_bias['orb_low']:.3f}",
                    annotation_position="bottom left", row=1, col=1,
                )
            v_colors = [l_yang if cl >= op else l_yin for op, cl in zip(intra_df["Open"], intra_df["Close"])]
            intra_fig.add_trace(
                go.Bar(x=intra_df.index, y=intra_df["Volume"], name="分時成交量", marker_color=v_colors, showlegend=False),
                row=2,
                col=1,
            )
            intra_fig.update_layout(
                height=560,
                xaxis_rangeslider_visible=False,
                hovermode="x unified",
                margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(
                intra_fig,
                width="stretch",
                alt=f"{ticker} {intraday_tf} 即市分時陰陽燭與 VWAP 均價線走勢圖，目前{intra_bias['bias']}",
            )

        # 4. Interactive Live Quote Board (My Custom Watchlist / Popular HK Stocks)
        with st.container(border=True):
            board_mode = st.segmented_control(
                "即市報價看板來源（點選表格任一列即可立即切換分析該股！）",
                ["⭐ 我的自定清單", "🔥 預設熱門港股"],
                default="⭐ 我的自定清單",
                key="live_board_source",
            ) or "⭐ 我的自定清單"

            if board_mode.startswith("⭐"):
                live_watch = dict(st.session_state["my_watchlist"])
                board_alt = "我的自定股票清單即時報價、升跌幅與日內位置表"
            else:
                live_watch = dict(WATCHLIST)
                board_alt = "熱門港股即時現價、升跌幅、日內位置與成交量一覽表"

            if ticker.endswith(".HK") and ticker not in live_watch:
                live_watch[ticker] = stock_name

            wl_df = fetch_watchlist_live(live_watch)
            if wl_df.empty:
                st.caption("暫未能載入觀察名單即時報價（美股或非港股代號請直接點選左側清單查看）。")
            else:
                sel_event = st.dataframe(
                    wl_df,
                    width="stretch",
                    hide_index=True,
                    on_select="rerun",
                    selection_mode="single-row",
                    key=f"live_board_tbl_{board_mode}",
                    alt=board_alt,
                )
                sel_rows = sel_event.selection.rows if sel_event and sel_event.selection else []
                if sel_rows:
                    chosen_ticker = str(wl_df.iloc[sel_rows[0]]["代號"])
                    if chosen_ticker and chosen_ticker != st.session_state["active_ticker"]:
                        st.session_state["active_ticker"] = chosen_ticker
                        st.rerun(scope="app")

    _render_live_market_panel()
