"""
HK Stock AI & Technical Analysis Dashboard (Cloud Edition)
Deployable on Streamlit Community Cloud / Hugging Face Spaces.

Research and educational tool only. Not investment advice.
"""
from __future__ import annotations

import importlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from magnitude_llm import PRESETS, probe_endpoint
from modules.data_loader import (
    COST,
    WATCHLIST,
    build_features,
    fit_single,
    load_csv,
    load_hsi_benchmark,
    load_price,
    make_dataset,
    normalize_ticker,
    resolve_stock_name,
)
from modules.tab_candle import render_tab_candle
from modules.tab_chart import render_tab_chart
from modules.tab_compass import render_tab_compass
from modules.tab_live import render_tab_live
from modules.tab_ml_ai import (
    render_tab_ai,
    render_tab_scan,
    render_tab_single,
    render_tab_walkforward,
)
from modules import ui_theme as _ui_theme_mod
from tech_analysis import (
    add_full_indicators,
    analyze_relative_strength,
    analyze_trend_outlook,
    analyze_weekly_timeframe,
    classify_candles,
    find_key_yin_yang_levels,
)
from walkforward import FEATURES_LOCAL as FEATURES
from watchlist_store import (
    get_admin_pin,
    is_github_sync_enabled,
    load_my_watchlist,
    save_my_watchlist,
)

st.set_page_config(
    page_title="港股陰陽燭與 AI 走勢分析 Dashboard（雲端版）",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="auto",
)

# Resolve device view mode (URL query param ?view=mobile|ipad|desktop supported)
_VIEW_LABELS = {
    "desktop": "🖥️ 桌面 / 自動",
    "ipad": "📲 iPad 平板",
    "mobile": "📱 手機介面",
}
_LABEL_TO_VIEW = {v: k for k, v in _VIEW_LABELS.items()}
if "device_view_mode" not in st.session_state:
    _qp_view = str(st.query_params.get("view", "desktop")).strip().lower()
    st.session_state["device_view_mode"] = (
        _VIEW_LABELS[_qp_view] if _qp_view in _VIEW_LABELS else _VIEW_LABELS["desktop"]
    )
_device_mode = _LABEL_TO_VIEW.get(st.session_state.get("device_view_mode", ""), "desktop")
_ui_theme_mod = importlib.reload(_ui_theme_mod)
_ui_theme_mod.apply_luxury_theme(device_mode=_device_mode)


def _load_latest_cloud_report_meta() -> dict | None:
    """Read latest scheduled cloud report metadata if available."""
    report_path = Path(__file__).resolve().parent / "reports" / "latest_report.json"
    if not report_path.exists():
        return None
    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return None


# ============================ Session State: Custom Watchlist ============================

def _read_cookie_watchlist() -> str:
    """Read per-user watchlist cookie directly from Streamlit request context."""
    try:
        val = st.context.cookies.get("hk_user_wl", "")
        return str(val or "").strip()
    except Exception:
        return ""


def _load_initial_watchlist() -> tuple[dict[str, str], bool]:
    """Load personal watchlist from URL (?wl=...) or browser cookie, else shared default list."""
    default_wl = load_my_watchlist()
    raw_saved = str(st.query_params.get("wl", "")).strip() or _read_cookie_watchlist()
    if not raw_saved:
        return default_wl, False

    personal_wl: dict[str, str] = {}
    for part in raw_saved.split(",")[:30]:
        norm_t = normalize_ticker(part)
        if norm_t and norm_t not in personal_wl:
            personal_wl[norm_t] = (
                default_wl.get(norm_t)
                or WATCHLIST.get(norm_t)
                or resolve_stock_name(norm_t)
            )
    if personal_wl:
        return personal_wl, True
    return default_wl, False


if "my_watchlist" not in st.session_state:
    _init_wl, _is_personal = _load_initial_watchlist()
    st.session_state["my_watchlist"] = _init_wl
    st.session_state["using_personal_wl"] = _is_personal

if "active_ticker" not in st.session_state:
    st.session_state["active_ticker"] = next(iter(st.session_state["my_watchlist"]), "0700.HK")


def _select_ticker(t: str) -> None:
    st.session_state["active_ticker"] = t


def _can_push_to_github() -> bool:
    """Allow GitHub writes only if ADMIN_PIN is unset or unlocked in this session."""
    pin = get_admin_pin()
    if not pin:
        return True
    return bool(st.session_state.get("admin_sync_unlocked", False))


def _sync_browser_local_storage() -> None:
    """
    Persist each user's personal watchlist directly in their own browser via Cookie
    (readable directly by Python `st.context.cookies` on next visit, even inside
    Streamlit Cloud HTTPS iframes) plus localStorage backup.
    """
    if st.session_state.pop("clear_local_wl", False):
        st.html(
            """
            <script>
            try {
                const isHttps = window.location.protocol === 'https:';
                const attrs = isHttps ? '; path=/; max-age=0; SameSite=None; Secure' : '; path=/; max-age=0; SameSite=Lax';
                document.cookie = 'hk_user_wl=' + attrs;
                localStorage.removeItem('hk_stock_user_wl_v1');
            } catch (e) {}
            </script>
            """,
            unsafe_allow_javascript=True,
        )
        return

    if st.session_state.get("using_personal_wl", False):
        safe_codes = [
            k for k in st.session_state.get("my_watchlist", {}).keys()
            if re.match(r"^[A-Z0-9.\-]{1,16}$", str(k))
        ]
        if safe_codes:
            joined = ",".join(safe_codes)
            st.html(
                f"""
                <script>
                try {{
                    const isHttps = window.location.protocol === 'https:';
                    const attrs = isHttps
                        ? '; path=/; max-age=31536000; SameSite=None; Secure'
                        : '; path=/; max-age=31536000; SameSite=Lax';
                    document.cookie = 'hk_user_wl={joined}' + attrs;
                    localStorage.setItem('hk_stock_user_wl_v1', '{joined}');
                }} catch (e) {{}}
                </script>
                """,
                unsafe_allow_javascript=True,
            )


def _persist_watchlist_change(wl: dict[str, str]) -> None:
    """
    Persist watchlist changes:
      - Admin unlocked: sync to GitHub (updates shared default + Telegram push).
      - Regular user (guest): save directly to user's computer (browser localStorage + URL).
    """
    if is_github_sync_enabled() and _can_push_to_github():
        synced, msg = save_my_watchlist(wl, allow_github_push=True)
        if "wl" in st.query_params:
            del st.query_params["wl"]
        st.session_state["using_personal_wl"] = False
        if msg:
            st.session_state["wl_sync_notice"] = (synced, msg)
    elif is_github_sync_enabled():
        if wl:
            st.query_params["wl"] = ",".join(wl.keys())
        elif "wl" in st.query_params:
            del st.query_params["wl"]
        st.session_state["using_personal_wl"] = True
        st.session_state["wl_sync_notice"] = (
            True,
            "💾 已自動儲存至你的本機電腦（下次直接開網頁會自動載入，不會影響他人）",
        )
    else:
        save_my_watchlist(wl, allow_github_push=False)
        if wl:
            st.query_params["wl"] = ",".join(wl.keys())
        st.session_state["using_personal_wl"] = True


def _remove_from_my_watchlist(t: str) -> None:
    wl = dict(st.session_state["my_watchlist"])
    if t in wl:
        del wl[t]
        st.session_state["my_watchlist"] = wl
        _persist_watchlist_change(wl)
        if st.session_state.get("active_ticker") == t:
            st.session_state["active_ticker"] = next(iter(wl), "0700.HK")


_sync_browser_local_storage()


# ============================ Header & Sidebar ============================

_hdr_l, _hdr_r = st.columns([3, 2], vertical_alignment="bottom")
with _hdr_l:
    st.title("📈 港股陰陽燭與 AI 走勢分析 Dashboard（雲端版）")
with _hdr_r:
    _picked_label = st.segmented_control(
        "顯示介面版本",
        list(_VIEW_LABELS.values()),
        key="device_view_mode",
    ) or _VIEW_LABELS["desktop"]
    _new_mode = _LABEL_TO_VIEW.get(_picked_label, "desktop")
    if _new_mode != _device_mode:
        st.query_params["view"] = _new_mode
        st.rerun()

_cloud_meta = _load_latest_cloud_report_meta()
if _cloud_meta and _cloud_meta.get("generated_at_hkt"):
    st.caption(
        f"☁️ 雲端定時報告最後更新：`{_cloud_meta['generated_at_hkt']}` · "
        "支援 **桌面 / iPad / 手機** 響應式介面 — **研究用途，非投資建議**"
    )
else:
    st.caption("☁️ 雲端版 · 支援 **桌面 / iPad / 手機** 響應式介面 — **研究用途，非投資建議**")

with st.sidebar:
    st.header("⭐ 我的自定股票清單")
    my_wl: dict[str, str] = st.session_state["my_watchlist"]
    active_t = st.session_state["active_ticker"]

    # Dropdown selector for My Custom Watchlist (stays compact regardless of list length)
    dropdown_options = list(my_wl.keys())
    if active_t and active_t not in dropdown_options:
        dropdown_options = [active_t] + dropdown_options

    if dropdown_options:
        def _on_dropdown_change() -> None:
            st.session_state["active_ticker"] = st.session_state["my_wl_dropdown"]

        # Keep dropdown synced with active_ticker (e.g. when clicked from live quote table)
        st.session_state["my_wl_dropdown"] = active_t if active_t in dropdown_options else dropdown_options[0]
        st.selectbox(
            "選擇分析股票",
            dropdown_options,
            format_func=lambda t: f"{t} · {my_wl.get(t) or resolve_stock_name(t)}",
            key="my_wl_dropdown",
            on_change=_on_dropdown_change,
        )
    else:
        st.info("清單為空，請展開「管理清單」加入。")

    # Collapsible sub-menu: Add & Manage custom watchlist (fixed scrollable height)
    with st.expander(f"＋ 管理清單 ({len(my_wl)})", expanded=False):
        admin_pin = get_admin_pin()
        if is_github_sync_enabled():
            if admin_pin:
                if st.session_state.get("admin_sync_unlocked", False):
                    st.caption("🔓 管理員已解鎖：增減將自動同步至 GitHub 與 Telegram")
                    if st.button("🔒 鎖定雲端寫入", key="btn_lock_admin", width="stretch"):
                        st.session_state["admin_sync_unlocked"] = False
                        st.rerun()
                else:
                    st.caption("💾 個人本機儲存模式：增減會自動存在你電腦的瀏覽器內，下次直接開網頁會自動還原（不影響他人）")
                    if st.session_state.get("using_personal_wl", False):
                        if st.button("↩️ 清除本機並恢復預設", key="btn_reset_default_wl", width="stretch"):
                            if "wl" in st.query_params:
                                del st.query_params["wl"]
                            st.session_state["clear_local_wl"] = True
                            st.session_state["my_watchlist"] = load_my_watchlist()
                            st.session_state["using_personal_wl"] = False
                            st.session_state["active_ticker"] = next(
                                iter(st.session_state["my_watchlist"]), "0700.HK"
                            )
                            st.rerun()
                    pin_input = st.text_input("管理員密碼（解鎖同步公用清單）", type="password", key="admin_pin_input")
                    if st.button("🔓 解鎖管理員同步", key="btn_unlock_admin", width="stretch"):
                        if pin_input == admin_pin:
                            st.session_state["admin_sync_unlocked"] = True
                            st.rerun()
                        else:
                            st.error("密碼不正確")
            else:
                st.caption("☁️ GitHub 自動同步已啟用（建議在 Secrets 加上 ADMIN_PIN 防止訪客改動）")
        else:
            st.caption("💾 本機模式（設定 GitHub Secrets 後可自動同步雲端）")

        sync_notice = st.session_state.pop("wl_sync_notice", None)
        if sync_notice:
            ok_sync, msg_sync = sync_notice
            (st.success if ok_sync else st.info)(msg_sync)

        with st.form("add_custom_stock_form", clear_on_submit=True):
            add_code = st.text_input("代號（如 02513 / AAPL）", value="")
            add_alias = st.text_input("名稱（留空自動抓取）", value="")
            submitted_add = st.form_submit_button("＋ 加入並分析", type="primary", width="stretch")
            if submitted_add and add_code.strip():
                norm_t = normalize_ticker(add_code)
                if norm_t:
                    display_nm = add_alias.strip() or resolve_stock_name(norm_t)
                    wl = dict(st.session_state["my_watchlist"])
                    wl[norm_t] = display_nm
                    st.session_state["my_watchlist"] = wl
                    _persist_watchlist_change(wl)
                    st.session_state["active_ticker"] = norm_t
                    st.rerun()

        if my_wl:
            st.caption("點選切換，按 ✕ 移除：")
            list_height = min(230, max(64, len(my_wl) * 46))
            with st.container(height=list_height, border=False, key="my_wl_list"):
                for idx_wl, (t_item, nm_item) in enumerate(list(my_wl.items())):
                    is_active = st.session_state["active_ticker"] == t_item
                    with st.container(border=True, key=f"wl_box_{idx_wl}"):
                        btn_col, del_col = st.columns([6, 1], gap="small", vertical_alignment="center")
                        with btn_col:
                            label_txt = (
                                f":blue[**▶ {t_item} {nm_item}**]"
                                if is_active
                                else f"{t_item} {nm_item}"
                            )
                            st.button(
                                label_txt,
                                key=f"sel_my_{t_item}",
                                type="tertiary",
                                width="stretch",
                                on_click=_select_ticker,
                                args=(t_item,),
                            )
                        with del_col:
                            st.button(
                                "✕",
                                key=f"del_my_{t_item}",
                                type="tertiary",
                                help=f"移除 {t_item}",
                                on_click=_remove_from_my_watchlist,
                                args=(t_item,),
                            )

        # Export / Import personal watchlist file directly to/from user's computer
        st.download_button(
            "💾 下載清單備份 (.json)",
            data=json.dumps(my_wl, ensure_ascii=False, indent=2),
            file_name="my_hk_watchlist.json",
            mime="application/json",
            width="stretch",
        )
        imp_file = st.file_uploader("📂 從電腦匯入清單 (.json)", type="json", key="import_wl_json")
        if imp_file is not None:
            try:
                loaded_json = json.loads(imp_file.getvalue().decode("utf-8"))
                if isinstance(loaded_json, dict) and loaded_json:
                    cleaned_wl = {
                        normalize_ticker(str(k)): str(v).strip() or resolve_stock_name(normalize_ticker(str(k)))
                        for k, v in loaded_json.items()
                        if normalize_ticker(str(k))
                    }
                    if cleaned_wl and cleaned_wl != my_wl:
                        st.session_state["my_watchlist"] = cleaned_wl
                        _persist_watchlist_change(cleaned_wl)
                        st.session_state["active_ticker"] = next(iter(cleaned_wl), "0700.HK")
                        st.rerun()
            except Exception as ex:
                st.error(f"匯入失敗：{ex}")

    with st.expander("🔥 熱門港股", expanded=False):
        preset_pick = st.selectbox(
            "選擇熱門港股",
            list(WATCHLIST),
            format_func=lambda t: f"{t} · {WATCHLIST[t]}",
            key="preset_quick_pick",
        )
        p_c1, p_c2 = st.columns(2)
        with p_c1:
            if st.button("立即查看", key="preset_view_btn", width="stretch"):
                st.session_state["active_ticker"] = preset_pick
                st.rerun()
        with p_c2:
            if st.button("加入清單", key="preset_add_btn", width="stretch"):
                wl = dict(st.session_state["my_watchlist"])
                wl[preset_pick] = WATCHLIST[preset_pick]
                st.session_state["my_watchlist"] = wl
                _persist_watchlist_change(wl)
                st.session_state["active_ticker"] = preset_pick
                st.rerun()

    ticker = st.session_state["active_ticker"]
    stock_name = my_wl.get(ticker) or resolve_stock_name(ticker)

    st.divider()

    # Collapsible settings menus styled as fixed-height single-line pill buttons
    with st.expander("📊 分析參數", expanded=False):
        period = st.select_slider("數據長度", ["1y", "2y", "3y", "5y", "max"], value="5y")
        horizon = st.select_slider("預測期（日）", [1, 3, 5, 10], value=1)
        up = st.file_uploader("上傳 CSV", type="csv")

    with st.expander("🧮 模型回測", expanded=False):
        model_kind = st.selectbox("模型類型", ["Logistic Regression", "Random Forest"])
        test_frac = st.slider("測試集比例", 0.1, 0.4, 0.25, 0.05)
        wf_min_train = st.number_input("最少訓練樣本", 100, 3000, 400, 50)
        wf_test_size = st.number_input("每期預測天數", 20, 250, 60, 10)
        wf_window = st.selectbox("訓練窗口", ["expanding", 500, 750, 1000, 1500])

    with st.expander("🤖 AI 設定", expanded=False):
        st.caption("☁️ 雲端版無法連線至本機 127.0.0.1（Ollama / LM Studio）；如需在網頁使用 AI 解讀，請選用雲端 OpenAI 相容端點並填入 API Key。")
        use_llm = st.toggle("啟用 LLM 解讀", value=False)
        preset = st.selectbox("後端服務", list(PRESETS))
        p = PRESETS[preset]
        llm_base = st.text_input("Base URL", value=p["base"], key=f"llm_base_{preset}")
        default_api_key = ""
        try:
            default_api_key = str(st.secrets.get("LLM_API_KEY", ""))
        except Exception:
            default_api_key = os.getenv("LLM_API_KEY", "")
        llm_key = st.text_input("API Key（雲端 API 必填）", value=default_api_key, type="password", key="llm_api_key")
        llm_model = ""
        if use_llm:
            st.button("↻ 重新偵測", key="llm_recheck_btn", width="stretch")
            with st.spinner("偵測模型..."):
                ok, avail, resolved_base, msg = probe_endpoint(llm_base, p["kind"], llm_key)
            llm_base = resolved_base
            llm_model = st.selectbox("選擇模型", avail or ["（偵測不到）"])
            if ok:
                st.success(msg)
            else:
                st.error(msg)

        use_blend = st.toggle("混合 LLM 意見", value=False, disabled=not use_llm)
        blend_w = st.slider("LLM 佔比上限", 0.0, 0.5, 0.15, 0.05, disabled=not use_blend)

    with st.expander("📰 新聞來源", expanded=False):
        use_av = st.toggle("Alpha Vantage", value=False)
        use_hkex = st.toggle("HKEX 披露易", value=True)


# ============================ Load Data & Run Analytics ============================

try:
    raw = load_csv(up) if up else load_price(ticker, period)
except Exception as e:
    st.error(f"載入數據失敗：{e}")
    st.stop()

df = add_full_indicators(raw)
all_feat = build_features(df)
data = make_dataset(df, horizon)

has_ml = False
model, te, prob, m = None, pd.DataFrame(), np.array([]), None
strat_s, bh_s = pd.Series(dtype=float), pd.Series(dtype=float)
p_up = 0.5

if len(data) < 40:
    st.warning(
        f"**{ticker}（{stock_name}）** 上市時間較短（目前共 {len(raw)} 個交易日，有效 ML 樣本 {len(data)} 日），"
        "暫時不足以訓練 ML 預測模型；以下仍會提供完整的 **陰陽燭位分析、技術圖表走勢解說與新聞**。",
        title="新股／短歷史數據提示",
    )
else:
    if len(data) < 150:
        st.warning(
            f"**{ticker}（{stock_name}）** 歷史數據較短（有效樣本 {len(data)} 個交易日），"
            "ML 模型訓練樣本偏少，預測結果僅供參考，請配合陰陽燭與技術走勢一同判斷。",
            title="樣本偏少提醒",
        )
    fit_res = fit_single(data, model_kind, test_frac, COST)
    latest_feat = all_feat.dropna(subset=FEATURES)
    if fit_res is not None and not latest_feat.empty:
        model, te, prob, m, strat_s, bh_s = fit_res
        p_up = float(model.predict_proba(latest_feat.iloc[[-1]][FEATURES])[0, 1])
        has_ml = True

candles = classify_candles(df)
levels = find_key_yin_yang_levels(df, candles, lookback=min(60, len(df)))
weekly_info = analyze_weekly_timeframe(df)
hsi_df = load_hsi_benchmark()
rel_hsi = analyze_relative_strength(df, hsi_df)
outlook = analyze_trend_outlook(
    df, candles, levels, p_up if has_ml else None, weekly=weekly_info, rel_hsi=rel_hsi
)

last_close = float(df["Close"].iloc[-1])
chg = float(df["Close"].pct_change().iloc[-1]) if len(df) > 1 else 0.0
latest_c = outlook["latest_candle"]


# ============================ Mobile Quick Stock Switcher ============================

if _device_mode == "mobile" and my_wl:
    _m_opts = list(my_wl.keys())
    if ticker and ticker not in _m_opts:
        _m_opts = [ticker] + _m_opts

    def _on_mobile_pick() -> None:
        st.session_state["active_ticker"] = st.session_state["mobile_quick_ticker"]

    st.session_state["mobile_quick_ticker"] = ticker if ticker in _m_opts else _m_opts[0]
    st.selectbox(
        "📱 快速切換股票（免開側邊欄）",
        _m_opts,
        format_func=lambda t: f"{t} · {my_wl.get(t) or resolve_stock_name(t)}",
        key="mobile_quick_ticker",
        on_change=_on_mobile_pick,
    )


# ============================ Top Summary KPIs & Banner ============================

_kpi_items = [
    (f"{ticker} 收市", f"{last_close:,.3f}", f"{chg:+.2%}"),
    ("技術走勢趨向", outlook["direction"].split("（")[0], f"評分 {outlook['score']:+d} / 100"),
    ("日週共振", outlook["resonance_label"].split("（")[0], weekly_info["weekly_candle"]),
    ("最新陰陽燭", latest_c["candle_type"], levels["streak_label"]),
    (
        f"ML {horizon}日升機率",
        f"{p_up:.1%}" if has_ml else "樣本不足",
        f"準確率 {m['accuracy']:.1%}" if (has_ml and m) else f"總交易日 {len(raw)}",
    ),
]

if _device_mode == "mobile":
    _mr1 = st.columns(2)
    for _col, (_lbl, _val, _dlt) in zip(_mr1, _kpi_items[:2]):
        _col.metric(_lbl, _val, _dlt, border=True)
    _mr2 = st.columns(2)
    for _col, (_lbl, _val, _dlt) in zip(_mr2, _kpi_items[2:4]):
        _col.metric(_lbl, _val, _dlt, border=True)
    st.metric(*_kpi_items[4], border=True)
elif _device_mode == "ipad":
    _ir1 = st.columns(3)
    for _col, (_lbl, _val, _dlt) in zip(_ir1, _kpi_items[:3]):
        _col.metric(_lbl, _val, _dlt, border=True)
    _ir2 = st.columns(2)
    for _col, (_lbl, _val, _dlt) in zip(_ir2, _kpi_items[3:]):
        _col.metric(_lbl, _val, _dlt, border=True)
else:
    _dcols = st.columns(5)
    for _col, (_lbl, _val, _dlt) in zip(_dcols, _kpi_items):
        _col.metric(_lbl, _val, _dlt, border=True)

alert_fn = getattr(st, outlook["tone"], st.info)
banner_body = outlook["summary"]
if outlook["ml_note"]:
    banner_body += f"\n\n{outlook['ml_note']}"
alert_fn(banner_body, title=f"走勢趨向總結：{outlook['direction']}（綜合評分 {outlook['score']:+d} 分）")


# ============================ Modular Tabs Dispatch ============================

tab_live, tab_compass, tab_chart, tab_candle, tab_single, tab_wf, tab_ai, tab_scan = st.tabs([
    "⚡ 即時報價與即市分時",
    "🧭 走勢趨向羅盤與建議",
    "📊 K線與技術圖表",
    "🕯️ 陰陽燭位解剖",
    "🧪 單次評估",
    "🔁 Walk-Forward",
    "🤖 AI 分析",
    "📋 批次掃描",
])

with tab_live:
    render_tab_live(ticker, stock_name)

with tab_compass:
    render_tab_compass(
        ticker,
        stock_name,
        df,
        levels,
        outlook,
        weekly_info,
        rel_hsi,
        ml_prob=p_up if has_ml else None,
        use_av=use_av,
        use_hkex=use_hkex,
    )

with tab_chart:
    render_tab_chart(ticker, stock_name, df, candles, levels, outlook, has_ml, te, prob)

with tab_candle:
    render_tab_candle(ticker, stock_name, last_close, candles, levels, outlook)

with tab_single:
    render_tab_single(ticker, has_ml, model, model_kind, m, strat_s, bh_s)

with tab_wf:
    render_tab_walkforward(
        ticker, data, int(wf_min_train), int(wf_test_size), wf_window,
        horizon, model_kind, use_llm, p_up, blend_w,
    )

with tab_ai:
    render_tab_ai(
        ticker, stock_name, horizon, df, all_feat, levels, outlook,
        last_close, chg, has_ml, p_up, m, use_llm, use_blend, blend_w,
        llm_base, p["kind"], llm_key, llm_model, use_av, use_hkex,
    )

with tab_scan:
    render_tab_scan(horizon, model_kind)
