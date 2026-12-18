"""
watchlist_store.py - Persistent local JSON storage for the user's custom stock watchlist.
"""
from __future__ import annotations

import json
from pathlib import Path

STORE_PATH = Path(__file__).resolve().parent / "my_watchlist.json"

DEFAULT_MY_WATCHLIST: dict[str, str] = {
    "0700.HK": "騰訊控股",
    "9988.HK": "阿里巴巴－SW",
    "2513.HK": "智譜",
    "1810.HK": "小米集團－W",
}


def load_my_watchlist() -> dict[str, str]:
    """Load user's custom watchlist from my_watchlist.json, creating defaults on first run."""
    if not STORE_PATH.exists():
        save_my_watchlist(DEFAULT_MY_WATCHLIST)
        return dict(DEFAULT_MY_WATCHLIST)
    try:
        data = json.loads(STORE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if str(k).strip()}
    except Exception:
        pass
    return dict(DEFAULT_MY_WATCHLIST)


def save_my_watchlist(watchlist: dict[str, str]) -> None:
    """Persist custom watchlist to local JSON file (best-effort on cloud filesystems)."""
    try:
        STORE_PATH.write_text(
            json.dumps(watchlist, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
