"""
modules/ui_theme.py - Luxury Cyber-Tech visual theme (Midnight Blue + Neon Cyan/Violet)
featuring 3D glossy pill buttons with reflective shine sweep and outward spreading glow.
"""
from __future__ import annotations

import streamlit as st


def apply_luxury_theme(device_mode: str = "desktop") -> None:
    """Inject Cyber-Tech luxury styling, 3D glossy pill button animations,
    and responsive Mobile / iPad layout rules.

    device_mode: "desktop" (auto-responsive), "ipad", or "mobile".
    """
    extra_mode_css = ""
    if device_mode == "mobile":
        extra_mode_css = """
        /* Forced Mobile Preview Mode (430px centered on large screens, 100% on phones) */
        .stMainBlockContainer {
            max-width: 430px !important;
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
            padding-top: 0.75rem !important;
            margin-left: auto !important;
            margin-right: auto !important;
        }
        h1 {
            font-size: 1.32rem !important;
            line-height: 1.3 !important;
        }
        h2, h3 {
            font-size: 1.08rem !important;
        }
        div[data-testid="stMetric"] {
            padding: 0.65rem 0.75rem !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.18rem !important;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.76rem !important;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.75rem !important;
        }
        /* Stack KPI & 5-column rows into clean 2-column grid on mobile */
        .stMainBlockContainer div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.5rem !important;
        }
        .stMainBlockContainer div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            flex: 1 1 46% !important;
            min-width: 46% !important;
        }
        /* Scrollable pill tabs for thumb swiping */
        div[data-baseweb="tab-list"] {
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
            -webkit-overflow-scrolling: touch !important;
            scrollbar-width: none !important;
            gap: 0.3rem !important;
            padding-bottom: 0.25rem !important;
        }
        div[data-baseweb="tab-list"]::-webkit-scrollbar {
            display: none !important;
        }
        button[data-baseweb="tab"] {
            flex: 0 0 auto !important;
            padding: 0.35rem 0.72rem !important;
            font-size: 0.84rem !important;
        }
        /* Keep Plotly charts within narrow viewport */
        div[data-testid="stPlotlyChart"] {
            overflow-x: auto !important;
        }
        """
    elif device_mode == "ipad":
        extra_mode_css = """
        /* Forced iPad / Tablet Layout Mode (900px centered on large monitors) */
        .stMainBlockContainer {
            max-width: 900px !important;
            padding-left: 1.2rem !important;
            padding-right: 1.2rem !important;
            padding-top: 1rem !important;
            margin-left: auto !important;
            margin-right: auto !important;
        }
        h1 {
            font-size: 1.7rem !important;
            line-height: 1.28 !important;
        }
        h2, h3 {
            font-size: 1.22rem !important;
        }
        div[data-testid="stMetric"] {
            padding: 0.8rem 0.9rem !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.38rem !important;
        }
        /* Balanced 3-column wrap for KPI rows on tablet */
        .stMainBlockContainer div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.65rem !important;
        }
        .stMainBlockContainer div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            flex: 1 1 30% !important;
            min-width: 28% !important;
        }
        div[data-baseweb="tab-list"] {
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
            -webkit-overflow-scrolling: touch !important;
            gap: 0.35rem !important;
        }
        button[data-baseweb="tab"] {
            flex: 0 0 auto !important;
            padding: 0.42rem 0.85rem !important;
            font-size: 0.92rem !important;
        }
        """

    st.html(
        """
        <style>
        /* Subtle ambient radial glow on app background */
        .stApp {
            background-image:
                radial-gradient(circle at 15% 10%, rgba(56, 189, 248, 0.08), transparent 38%),
                radial-gradient(circle at 85% 15%, rgba(168, 85, 247, 0.08), transparent 40%),
                radial-gradient(circle at 50% 95%, rgba(37, 99, 235, 0.06), transparent 45%);
        }

        /* Outward spreading halo animation for glossy 3D pill buttons */
        @keyframes pillOutwardSpread {
            0% {
                transform: scale(0.96);
                opacity: 0.78;
            }
            100% {
                transform: scale(1.16, 1.48);
                opacity: 0;
            }
        }

        /* Primary 3D Glossy Pill Buttons (Cyber Cyan -> Electric Violet) */
        button[kind="primary"],
        button[kind="primaryFormSubmit"] {
            position: relative !important;
            overflow: visible !important;
            border-radius: 9999px !important;
            border: 1px solid rgba(125, 211, 252, 0.55) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            letter-spacing: 0.02em !important;
            background: linear-gradient(
                180deg,
                rgba(255, 255, 255, 0.28) 0%,
                rgba(255, 255, 255, 0.04) 48%,
                rgba(0, 0, 0, 0.14) 100%
            ),
            linear-gradient(135deg, #0EA5E9 0%, #3B82F6 50%, #7C3AED 100%) !important;
            box-shadow:
                inset 0 1.5px 1px rgba(255, 255, 255, 0.65),
                inset 0 -2px 4px rgba(15, 23, 42, 0.45),
                0 4px 0 #1E3A8A,
                0 8px 18px rgba(14, 165, 233, 0.32) !important;
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.28s cubic-bezier(0.22, 1, 0.36, 1),
                        filter 0.22s ease !important;
            isolation: isolate;
        }

        /* Reflective diagonal glass shine layer */
        button[kind="primary"]::before,
        button[kind="primaryFormSubmit"]::before,
        button[kind="secondary"]::before,
        button[kind="secondaryFormSubmit"]::before {
            content: "";
            position: absolute;
            inset: 0;
            border-radius: 9999px;
            background: linear-gradient(
                115deg,
                transparent 18%,
                rgba(255, 255, 255, 0.48) 48%,
                rgba(255, 255, 255, 0.12) 56%,
                transparent 78%
            );
            background-size: 220% 100%;
            background-position: 140% 0;
            pointer-events: none;
            transition: background-position 0.65s ease;
        }

        /* Outward spreading neon halo ring */
        button[kind="primary"]::after,
        button[kind="primaryFormSubmit"]::after,
        button[kind="secondary"]::after,
        button[kind="secondaryFormSubmit"]::after {
            content: "";
            position: absolute;
            inset: -2px;
            border-radius: 9999px;
            border: 2px solid rgba(56, 189, 248, 0.72);
            opacity: 0;
            pointer-events: none;
            z-index: -1;
        }

        button[kind="primary"]:hover,
        button[kind="primaryFormSubmit"]:hover {
            transform: translateY(-2px) scale(1.02) !important;
            filter: brightness(1.08);
            box-shadow:
                inset 0 1.5px 2px rgba(255, 255, 255, 0.8),
                inset 0 -2px 4px rgba(15, 23, 42, 0.4),
                0 6px 0 #1E3A8A,
                0 0 22px rgba(56, 189, 248, 0.72),
                0 0 42px rgba(139, 92, 246, 0.50),
                0 12px 28px rgba(14, 165, 233, 0.42) !important;
        }

        button[kind="primary"]:hover::before,
        button[kind="primaryFormSubmit"]:hover::before,
        button[kind="secondary"]:hover::before,
        button[kind="secondaryFormSubmit"]:hover::before {
            background-position: -60% 0;
        }

        button[kind="primary"]:hover::after,
        button[kind="primaryFormSubmit"]:hover::after {
            border-color: rgba(56, 189, 248, 0.85);
            box-shadow: 0 0 20px rgba(139, 92, 246, 0.65);
            animation: pillOutwardSpread 0.75s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }

        button[kind="primary"]:active,
        button[kind="primaryFormSubmit"]:active {
            transform: translateY(2px) scale(0.99) !important;
            box-shadow:
                inset 0 2px 4px rgba(15, 23, 42, 0.5),
                0 1px 0 #1E3A8A,
                0 0 14px rgba(56, 189, 248, 0.55) !important;
        }

        /* Secondary 3D Frosted Midnight Glass Pill Buttons */
        button[kind="secondary"],
        button[kind="secondaryFormSubmit"] {
            position: relative !important;
            overflow: visible !important;
            border-radius: 9999px !important;
            border: 1px solid rgba(56, 189, 248, 0.35) !important;
            color: #E2E8F0 !important;
            font-weight: 500 !important;
            background: linear-gradient(
                180deg,
                rgba(255, 255, 255, 0.14) 0%,
                rgba(255, 255, 255, 0.02) 50%,
                rgba(0, 0, 0, 0.18) 100%
            ),
            linear-gradient(135deg, #1E293B 0%, #0F172A 100%) !important;
            box-shadow:
                inset 0 1px 1px rgba(255, 255, 255, 0.32),
                inset 0 -2px 3px rgba(0, 0, 0, 0.45),
                0 3px 0 #090E1A,
                0 6px 14px rgba(2, 6, 23, 0.45) !important;
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.28s cubic-bezier(0.22, 1, 0.36, 1),
                        border-color 0.22s ease !important;
            isolation: isolate;
        }

        button[kind="secondary"]:hover,
        button[kind="secondaryFormSubmit"]:hover {
            transform: translateY(-2px) scale(1.015) !important;
            border-color: rgba(56, 189, 248, 0.78) !important;
            color: #FFFFFF !important;
            box-shadow:
                inset 0 1px 1.5px rgba(255, 255, 255, 0.45),
                0 5px 0 #090E1A,
                0 0 18px rgba(56, 189, 248, 0.48),
                0 0 32px rgba(139, 92, 246, 0.30) !important;
        }

        button[kind="secondary"]:hover::after,
        button[kind="secondaryFormSubmit"]:hover::after {
            border-color: rgba(56, 189, 248, 0.65);
            animation: pillOutwardSpread 0.75s cubic-bezier(0.16, 1, 0.3, 1) forwards;
        }

        button[kind="secondary"]:active,
        button[kind="secondaryFormSubmit"]:active {
            transform: translateY(1.5px) scale(0.99) !important;
            box-shadow:
                inset 0 2px 4px rgba(0, 0, 0, 0.5),
                0 1px 0 #090E1A !important;
        }

        /* Luxury Glass KPI Metric Cards with subtle neon rim on hover */
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(17, 27, 48, 0.92), rgba(11, 17, 32, 0.96)) !important;
            border: 1px solid rgba(56, 189, 248, 0.22) !important;
            border-radius: 14px !important;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.08),
                0 6px 18px rgba(2, 6, 23, 0.45) !important;
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.25s ease;
        }

        div[data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            border-color: rgba(56, 189, 248, 0.55) !important;
            box-shadow:
                inset 0 1px 0 rgba(255, 255, 255, 0.14),
                0 0 18px rgba(56, 189, 248, 0.22),
                0 10px 22px rgba(2, 6, 23, 0.55) !important;
        }

        /* Polished Tabs bar */
        button[data-baseweb="tab"] {
            border-radius: 9999px !important;
            padding: 0.35rem 0.95rem !important;
            white-space: nowrap !important;
            transition: background 0.2s ease, color 0.2s ease, box-shadow 0.2s ease;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, rgba(14, 165, 233, 0.24), rgba(124, 58, 237, 0.24)) !important;
            box-shadow: 0 0 14px rgba(56, 189, 248, 0.28) !important;
        }

        /* Enforce strict single-line fixed-height pill buttons inside sidebar */
        section[data-testid="stSidebar"] button[kind="primary"],
        section[data-testid="stSidebar"] button[kind="primaryFormSubmit"],
        section[data-testid="stSidebar"] button[kind="secondary"],
        section[data-testid="stSidebar"] button[kind="secondaryFormSubmit"] {
            height: 40px !important;
            min-height: 40px !important;
            max-height: 40px !important;
            padding-left: 14px !important;
            padding-right: 14px !important;
            white-space: nowrap !important;
        }
        section[data-testid="stSidebar"] button p {
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            margin: 0 !important;
        }

        /* Sidebar Expanders styled as fixed-size single-line 3D glossy pill buttons */
        section[data-testid="stSidebar"] [data-testid="stExpander"] {
            border: none !important;
            background: transparent !important;
            box-shadow: none !important;
            margin-bottom: 0.35rem !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] details {
            border: none !important;
            background: transparent !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] summary {
            position: relative !important;
            height: 42px !important;
            min-height: 42px !important;
            max-height: 42px !important;
            padding: 0 16px !important;
            border-radius: 9999px !important;
            border: 1px solid rgba(56, 189, 248, 0.38) !important;
            color: #E2E8F0 !important;
            font-weight: 600 !important;
            display: flex !important;
            align-items: center !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            background: linear-gradient(
                180deg,
                rgba(255, 255, 255, 0.14) 0%,
                rgba(255, 255, 255, 0.02) 50%,
                rgba(0, 0, 0, 0.18) 100%
            ),
            linear-gradient(135deg, #172554 0%, #0F172A 100%) !important;
            box-shadow:
                inset 0 1px 1px rgba(255, 255, 255, 0.34),
                inset 0 -2px 3px rgba(0, 0, 0, 0.45),
                0 3px 0 #090E1A,
                0 6px 14px rgba(2, 6, 23, 0.45) !important;
            transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1),
                        box-shadow 0.25s ease,
                        border-color 0.2s ease !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] summary p {
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            margin: 0 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
            transform: translateY(-1.5px) scale(1.01) !important;
            border-color: rgba(56, 189, 248, 0.82) !important;
            color: #FFFFFF !important;
            box-shadow:
                inset 0 1px 1.5px rgba(255, 255, 255, 0.5),
                0 4px 0 #090E1A,
                0 0 16px rgba(56, 189, 248, 0.50),
                0 0 28px rgba(139, 92, 246, 0.32) !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] details[open] > summary {
            border-color: rgba(56, 189, 248, 0.85) !important;
            background: linear-gradient(
                180deg,
                rgba(255, 255, 255, 0.22) 0%,
                rgba(255, 255, 255, 0.04) 50%,
                rgba(0, 0, 0, 0.14) 100%
            ),
            linear-gradient(135deg, #0284C7 0%, #3B82F6 55%, #6D28D9 100%) !important;
            color: #FFFFFF !important;
            box-shadow:
                inset 0 1px 1.5px rgba(255, 255, 255, 0.6),
                0 3px 0 #1E3A8A,
                0 0 16px rgba(56, 189, 248, 0.45) !important;
        }
        section[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {
            margin-top: 6px !important;
            padding: 10px 10px 8px 10px !important;
            border-radius: 14px !important;
            border: 1px solid rgba(56, 189, 248, 0.22) !important;
            background: rgba(11, 17, 32, 0.78) !important;
        }

        /* Compact fixed-height single-line pill boxes for My Watchlist items */
        .st-key-my_wl_list > div {
            gap: 0.35rem !important;
        }
        .st-key-my_wl_list [class*="st-key-wl_box_"] {
            height: 38px !important;
            min-height: 38px !important;
            max-height: 38px !important;
            padding: 0 10px !important;
            border-radius: 9999px !important;
            border: 1px solid rgba(56, 189, 248, 0.28) !important;
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.92)) !important;
            display: flex !important;
            align-items: center !important;
            overflow: hidden !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }
        .st-key-my_wl_list [class*="st-key-wl_box_"]:hover {
            border-color: rgba(56, 189, 248, 0.75) !important;
            box-shadow: 0 0 12px rgba(56, 189, 248, 0.32) !important;
        }
        .st-key-my_wl_list [class*="st-key-wl_box_"] button {
            height: 30px !important;
            min-height: 30px !important;
            max-height: 30px !important;
            padding: 0 4px !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
        }

        /* ==================== Auto Responsive Rules (Real Phone & iPad) ==================== */
        @media (max-width: 1024px) {
            .stMainBlockContainer {
                padding-left: 1rem !important;
                padding-right: 1rem !important;
                padding-top: 0.9rem !important;
            }
            h1 {
                font-size: 1.65rem !important;
                line-height: 1.28 !important;
            }
            div[data-baseweb="tab-list"] {
                overflow-x: auto !important;
                flex-wrap: nowrap !important;
                -webkit-overflow-scrolling: touch !important;
            }
            button[data-baseweb="tab"] {
                flex: 0 0 auto !important;
                padding: 0.4rem 0.82rem !important;
            }
            .stMainBlockContainer div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: 0.6rem !important;
            }
            .stMainBlockContainer div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                flex: 1 1 30% !important;
                min-width: 28% !important;
            }
        }

        @media (max-width: 640px) {
            .stMainBlockContainer {
                padding-left: 0.65rem !important;
                padding-right: 0.65rem !important;
                padding-top: 0.65rem !important;
            }
            h1 {
                font-size: 1.3rem !important;
                line-height: 1.3 !important;
            }
            h2, h3 {
                font-size: 1.06rem !important;
            }
            div[data-testid="stMetric"] {
                padding: 0.65rem 0.72rem !important;
            }
            div[data-testid="stMetricValue"] {
                font-size: 1.16rem !important;
            }
            div[data-testid="stMetricLabel"] p {
                font-size: 0.75rem !important;
            }
            .stMainBlockContainer div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                flex: 1 1 46% !important;
                min-width: 46% !important;
            }
            button[data-baseweb="tab"] {
                padding: 0.34rem 0.68rem !important;
                font-size: 0.83rem !important;
            }
            div[data-testid="stPlotlyChart"] {
                overflow-x: auto !important;
            }
        }

        __EXTRA_MODE_CSS__
        </style>
        """.replace("__EXTRA_MODE_CSS__", extra_mode_css)
    )
