"""
modules/tab_ml_ai.py - Single-split ML evaluation, Walk-Forward backtest,
AI LLM interpretation + News, and Watchlist batch scanner tabs.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from magnitude_llm import analyze_with_llm, blend, build_context
from modules.data_loader import (
    COST,
    WATCHLIST,
    build_features,
    load_news_cached,
    load_price,
    make_dataset,
)
from tech_analysis import (
    add_full_indicators,
    analyze_trend_outlook,
    classify_candles,
    find_key_yin_yang_levels,
)
from walkforward import FEATURES_LOCAL as FEATURES, WFParams, make_model, walk_forward


def render_tab_single(
    ticker: str,
    has_ml: bool,
    model: Any,
    model_kind: str,
    m: dict[str, Any] | None,
    strat_s: pd.Series,
    bh_s: pd.Series,
) -> None:
    """Render single-split ML evaluation tab."""
    if not has_ml or m is None:
        st.info("此股票上市交易日數不足，暫無 ML 單次評估結果。")
        return

    a, b = st.columns(2)
    with a:
        st.subheader("混淆矩陣")
        st.dataframe(
            pd.DataFrame(m["cm"], index=["實際跌", "實際升"], columns=["預測跌", "預測升"]),
            width="stretch",
            alt=f"{ticker} 單次切分模型預測混淆矩陣",
        )
        st.caption("單次切分只睇一段市場，受 regime 影響大。請以 Walk-Forward 為準。")
        st.subheader("累積回報")
        st.line_chart(
            pd.DataFrame({
                "策略": (1 + strat_s.fillna(0)).cumprod(),
                "BuyHold": (1 + bh_s.fillna(0)).cumprod(),
            }),
            alt=f"{ticker} 單次切分策略與買入持有累積回報比較",
        )
    with b:
        st.subheader("特徵權重 / 重要性")
        if model_kind == "Logistic Regression":
            imp = pd.Series(
                model.named_steps["logisticregression"].coef_[0], index=FEATURES
            ).sort_values()
        else:
            imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
        st.bar_chart(imp, alt=f"{ticker} {model_kind} 模型各特徵權重分佈")


def render_tab_walkforward(
    ticker: str,
    data: pd.DataFrame,
    wf_min_train: int,
    wf_test_size: int,
    wf_window: str | int,
    horizon: int,
    model_kind: str,
    use_llm: bool,
    p_up: float,
    blend_w: float,
) -> None:
    """Render Walk-Forward out-of-sample validation and blending test tab."""
    st.subheader("Walk-Forward 樣本外驗證")
    st.caption("每期用歷史訓練、預測未來、然後向前移。呢個先係真實表現。")

    if st.button("執行 Walk-Forward", type="primary"):
        wp = WFParams(
            min_train=int(wf_min_train),
            test_size=int(wf_test_size),
            window=wf_window,
            horizon=horizon,
            model=model_kind,
            cost=COST,
            purge=horizon,
        )
        with st.spinner("rolling 訓練中..."):
            res = walk_forward(data, wp)

        if res.get("error"):
            st.error(res["error"])
        else:
            s = res["stats"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("OOS 準確率", f"{s['準確率']:.1%}", "隨機基準 50%", border=True)
            k2.metric("AUC", f"{s['AUC']:.3f}" if s["AUC"] == s["AUC"] else "N/A", border=True)
            k3.metric("Brier", f"{s['Brier']:.3f}" if s["Brier"] == s["Brier"] else "N/A", border=True)
            k4.metric("OOS 天數", s["OOS 天數"], border=True)

            pv = s["_binom_p_value"]
            if pv == pv:
                (st.success if pv < 0.05 else st.warning)(
                    f"二項檢定 p-value = **{pv:.3f}** → {s['顯著性']}"
                )
                if pv >= 0.05:
                    st.error("⚠️ 呢個模型喺樣本外**無法拒絕「同 random 無分別」**。請唔好根據佢落場。")

            c = st.columns(3)
            c[0].metric("策略累計回報", f"{s['策略累計回報']:+.2%}", border=True)
            c[1].metric("BuyHold 回報", f"{s['BuyHold 回報']:+.2%}", border=True)
            c[2].metric("Sharpe（策略 / BH）", f"{s['策略 Sharpe']:.2f} / {s['BuyHold Sharpe']:.2f}", border=True)
            c2_ = st.columns(3)
            c2_[0].metric("最大回撤", f"{s['最大回撤']:.2%}", border=True)
            c2_[1].metric("換倉次數", s["換倉次數"], border=True)
            c2_[2].metric("持倉勝率", f"{s['持倉勝率']:.1%}" if s["持倉勝率"] == s["持倉勝率"] else "N/A", border=True)

            st.line_chart(res["curve"], alt=f"{ticker} Walk-Forward 策略與買入持有權益曲線")

            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**每期準確率**")
                fc = res["folds"].copy()
                st.bar_chart(fc.set_axis(fc["起始"].astype(str))["準確率"], alt=f"{ticker} Walk-Forward 各期準確率")
            with g2:
                st.markdown("**每期預測機率分佈**")
                st.bar_chart(fc.set_axis(fc["起始"].astype(str))["平均機率"], alt=f"{ticker} Walk-Forward 各期平均預測機率")

            with st.expander("逐期明細"):
                st.dataframe(fc, width="stretch", hide_index=True, alt=f"{ticker} Walk-Forward 逐期表現明細")

            st.info("點解每期準確率差咁遠？因為市場 regime 會變。如果某幾期好、某幾期差，代表模型只在特定市況有效。")

    st.divider()
    st.subheader("🧬 Blending 效果測試（回答「加 LLM 有冇用」）")
    st.caption("用同一組 walk-forward fold，比較純 ML vs ML+LLM 混合。")
    if not use_llm:
        st.info("請先在 sidebar 開啟 LLM。")
    else:
        st.warning("此測試每期都要呼叫 LLM，會慢 + 花 token。而且 LLM 唔知歷史數據，各期用同一個當前觀點，實際意義有限。")
        if st.button("執行 Blending 對比（慢）"):
            wp = WFParams(
                min_train=int(wf_min_train), test_size=int(wf_test_size),
                window=wf_window, horizon=horizon, model=model_kind, cost=COST, purge=horizon,
            )

            def blended_override(mdl, X):
                base = mdl.predict_proba(X)[:, 1]
                fake = {"ok": True, "p_up": p_up, "confidence": 50.0}
                return [blend(b, fake, blend_w) for b in base]

            res_a = walk_forward(data, wp)
            res_b = walk_forward(data, wp, prob_override=blended_override)
            if res_a.get("error") or res_b.get("error"):
                st.error(res_a.get("error") or res_b.get("error"))
            else:
                cmp = pd.DataFrame({
                    "指標": ["準確率", "AUC", "Brier", "策略回報", "Sharpe", "p-value"],
                    "純 ML": [
                        res_a["stats"]["準確率"], res_a["stats"]["AUC"], res_a["stats"]["Brier"],
                        res_a["stats"]["策略累計回報"], res_a["stats"]["策略 Sharpe"], res_a["stats"]["_binom_p_value"],
                    ],
                    "ML+LLM": [
                        res_b["stats"]["準確率"], res_b["stats"]["AUC"], res_b["stats"]["Brier"],
                        res_b["stats"]["策略累計回報"], res_b["stats"]["策略 Sharpe"], res_b["stats"]["_binom_p_value"],
                    ],
                })
                st.dataframe(cmp, width="stretch", hide_index=True, alt="純 ML 與 ML 加 LLM 混合指標對比")
                st.caption("注意：呢個測試用「當前」LLM 觀點套落所有歷史 fold，唔係真時序模擬，只作方向參考。")


def render_tab_ai(
    ticker: str,
    stock_name: str,
    horizon: int,
    df: pd.DataFrame,
    all_feat: pd.DataFrame,
    levels: dict[str, Any],
    outlook: dict[str, Any],
    last_close: float,
    chg: float,
    has_ml: bool,
    p_up: float,
    m: dict[str, Any] | None,
    use_llm: bool,
    use_blend: bool,
    blend_w: float,
    llm_base: str,
    llm_kind: str,
    llm_key: str,
    llm_model: str,
    use_av: bool,
    use_hkex: bool,
) -> None:
    """Render AI LLM interpretation and News tab."""
    st.subheader("AI 解讀 + 新聞綜合")
    st.warning("此層**唔提升預測準確率**。LLM 冇實時報價，可能 hallucinate。判斷請配合圖表與 Walk-Forward 分頁。")

    with st.spinner("抓取新聞..."):
        news = load_news_cached(ticker, stock_name, use_av=use_av, use_hkex=use_hkex)

    def _fmt(val, fmt: str) -> str:
        return format(float(val), fmt) if pd.notna(val) else "N/A"

    latest_c = outlook["latest_candle"]
    quant = {
        "收市價": f"{last_close:,.3f}",
        "今日漲跌": f"{chg:+.2%}",
        "最新陰陽燭形態": f"{latest_c['pattern']}（{levels['streak_label']}）",
        "陽燭支撐位": f"{levels['yang_support_price']:,.3f}（{levels['yang_support_date']}）",
        "陰燭阻力位": f"{levels['yin_resist_price']:,.3f}（{levels['yin_resist_date']}）",
        "技術走勢綜合評分": f"{outlook['score']:+d} / 100（{outlook['direction']}）",
        "RSI14": _fmt(df["RSI14"].iloc[-1], ".1f"),
        "MACD 柱": _fmt(df["MACD_hist"].iloc[-1], "+.4f"),
        "KDJ (K/D/J)": f"{_fmt(df['K'].iloc[-1], '.1f')} / {_fmt(df['D'].iloc[-1], '.1f')} / {_fmt(df['J'].iloc[-1], '.1f')}",
        "%B (布林)": _fmt(df["BB_pctb"].iloc[-1], ".2f"),
        "MA5/MA20 偏離": _fmt(all_feat["ma_5_20"].iloc[-1], "+.2%"),
        "MA20/MA60 偏離": _fmt(all_feat["ma_20_60"].iloc[-1], "+.2%"),
        "量比 (vs 20日均量)": _fmt(df["VOL_RATIO"].iloc[-1], ".2f") + "x",
    }

    if not use_llm:
        st.info("喺 sidebar 開啟「啟用 LLM 解讀」。")
    else:
        can_run_llm = bool(llm_model and llm_model != "（偵測不到）")
        if not can_run_llm:
            st.error("尚未偵測到可用模型，請先確認左側邊欄已成功連線到 LM Studio / Ollama。")

        if st.button("生成 AI 分析", type="primary", disabled=not can_run_llm, key="btn_run_ai_analysis"):
            ctx = build_context(
                ticker, stock_name, horizon, quant,
                news["title"].tolist() if not news.empty else [],
                p_up, m["accuracy"] if (has_ml and m) else None,
            )
            with st.spinner(f"正在呼叫 {llm_model}（本機 CPU 推論可能需要 30–90 秒，請稍候）..."):
                try:
                    res = analyze_with_llm(llm_base, llm_kind, llm_key, llm_model, ctx, 0.1)
                except Exception as e:
                    res = {"ok": False, "error": f"呼叫失敗：{e}", "raw": ""}
            st.session_state["last_ai_result"] = {"ticker": ticker, "res": res}

        saved_ai = st.session_state.get("last_ai_result")
        if saved_ai and saved_ai.get("ticker") == ticker:
            res = saved_ai["res"]
            if res.get("ok"):
                with st.container(border=True):
                    if res.get("fallback_text"):
                        st.info("模型以純文字回覆（未嚴格遵從 JSON 格式），以下直接顯示其分析結果：")
                        st.markdown(res["summary"])
                    else:
                        x1, x2, x3 = st.columns(3)
                        x1.metric("LLM 判斷", res["bias"], border=True)
                        x2.metric("LLM 上升機率", f"{res['p_up']:.1%}", border=True)
                        x3.metric("LLM 信心", f"{res['confidence']:.0f}/100", border=True)
                        if res["summary"]:
                            st.markdown(f"**總結**：{res['summary']}")
                        d1, d2 = st.columns(2)
                        with d1:
                            st.markdown("**支持因素**")
                            for x in res["drivers"]:
                                st.markdown(f"- {x}")
                        with d2:
                            st.markdown("**風險因素**")
                            for x in res["risks"]:
                                st.markdown(f"- {x}")
                        if use_blend:
                            mixed = blend(p_up, res, blend_w)
                            st.divider()
                            m1, m2 = st.columns(2)
                            m1.metric("純 ML", f"{p_up:.1%}", border=True)
                            m2.metric("混合後（未驗證）", f"{mixed:.1%}", f"{mixed - p_up:+.1%}", border=True)
                            st.caption(
                                f"LLM 有效權重 = {blend_w} × {res['confidence']/100:.2f} "
                                f"= {blend_w * res['confidence']/100:.1%}"
                            )

                if res.get("reasoning") or res.get("raw"):
                    with st.expander("查看模型推理過程 / 原始回覆"):
                        if res.get("reasoning"):
                            st.markdown("**思考過程（Reasoning）**")
                            st.code(res["reasoning"])
                        if res.get("raw"):
                            st.markdown("**原始回覆**")
                            st.code(res["raw"])
            else:
                st.error(res.get("error", "解析失敗"))
                if res.get("raw"):
                    st.code(res.get("raw", ""))

    st.divider()
    st.markdown("**近期新聞 / 公告**")
    if news.empty:
        st.caption("抓唔到。港股英文來源少，或需要 API key — 可雙擊「檢查新聞來源.bat」測試。")
    else:
        show = news[["date", "title", "source", "sentiment"]].copy()
        show["date"] = show["date"].dt.strftime("%m-%d %H:%M")
        st.dataframe(show, width="stretch", hide_index=True, alt=f"{ticker} 近期新聞與標題情感列表")
        st.caption(f"標題情感均值 {news['sentiment'].mean():+.2f}（詞典法，極粗糙）")


def render_tab_scan(horizon: int, model_kind: str) -> None:
    """Render batch watchlist scanner tab."""
    st.subheader("📋 批次掃描（含陰陽燭與技術走勢趨向）")
    st.caption("結合 ML 升機率、最新陰陽燭與技術綜合評分。掃描結果唔係選股建議。")
    scan_target = st.segmented_control(
        "選擇掃描對象",
        ["⭐ 我的自定清單", "🔥 預設熱門港股"],
        default="⭐ 我的自定清單",
        key="batch_scan_target",
    ) or "⭐ 我的自定清單"
    target_dict = dict(st.session_state["my_watchlist"]) if scan_target.startswith("⭐") else dict(WATCHLIST)

    if st.button("掃描全部（需時）", type="primary"):
        rows = []
        for t, nm in target_dict.items():
            try:
                raw_t = load_price(t, "2y")
                df_t = add_full_indicators(raw_t)
                c_t = classify_candles(df_t)
                lv_t = find_key_yin_yang_levels(df_t, c_t, lookback=min(60, len(df_t)))
                d = make_dataset(df_t, horizon)
                pr = np.nan
                if len(d) >= 100:
                    md = make_model(model_kind)
                    cut = int(len(d) * 0.8)
                    md.fit(d.iloc[:cut][FEATURES], d.iloc[:cut]["y"].astype(int))
                    latest_t = build_features(df_t).dropna(subset=FEATURES)
                    pr = float(md.predict_proba(latest_t.iloc[[-1]][FEATURES])[0, 1])
                out_t = analyze_trend_outlook(df_t, c_t, lv_t, pr if pd.notna(pr) else None)
                rows.append({
                    "股票": t,
                    "名稱": nm,
                    "收市": round(float(raw_t["Close"].iloc[-1]), 3),
                    "最新陰陽燭": c_t["candle_type"].iloc[-1],
                    "技術評分": out_t["score"],
                    "走勢趨向": out_t["direction"],
                    "陽燭支撐": round(lv_t["yang_support_price"], 3),
                    "陰燭阻力": round(lv_t["yin_resist_price"], 3),
                    "ML 升機率": pr,
                })
            except Exception as ex:
                rows.append({
                    "股票": t,
                    "名稱": nm,
                    "收市": np.nan,
                    "最新陰陽燭": "-",
                    "技術評分": np.nan,
                    "走勢趨向": f"失敗：{ex}"[:24],
                    "陽燭支撐": np.nan,
                    "陰燭阻力": np.nan,
                    "ML 升機率": np.nan,
                })
        st.dataframe(
            pd.DataFrame(rows).sort_values("技術評分", ascending=False),
            width="stretch",
            hide_index=True,
            alt="港股觀察名單陰陽燭、技術走勢評分與 ML 預測一覽表",
        )
