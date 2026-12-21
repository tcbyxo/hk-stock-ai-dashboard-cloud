"""
watchlist_store.py - Persistent storage for the user's custom stock watchlist.
Supports both local JSON storage (my_watchlist.json) and automatic GitHub Contents API
sync so changes made on Streamlit Community Cloud persist across sleep/wake cycles
and automatically update the GitHub Actions Telegram push list.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import requests

STORE_PATH = Path(__file__).resolve().parent / "my_watchlist.json"

DEFAULT_MY_WATCHLIST: dict[str, str] = {
    "0700.HK": "騰訊控股",
    "9988.HK": "阿里巴巴－SW",
    "2513.HK": "智譜",
    "1810.HK": "小米集團－W",
}


def _get_setting(key: str, default: str = "") -> str:
    """Read setting from Streamlit secrets first, then environment variables."""
    try:
        import streamlit as st
        val = st.secrets.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


def github_sync_config() -> dict[str, str]:
    """Return GitHub Contents API config if GITHUB_TOKEN and GITHUB_REPO are set."""
    token = _get_setting("GITHUB_TOKEN")
    repo = _get_setting("GITHUB_REPO")
    branch = _get_setting("GITHUB_BRANCH", "main") or "main"
    path = _get_setting("GITHUB_WATCHLIST_PATH", "my_watchlist.json") or "my_watchlist.json"
    return {
        "enabled": "1" if (token and repo) else "",
        "token": token,
        "repo": repo,
        "branch": branch,
        "path": path.lstrip("/"),
    }


def get_admin_pin() -> str:
    """Return optional ADMIN_PIN from Streamlit secrets or env to protect GitHub writes."""
    return _get_setting("ADMIN_PIN", "")


def is_github_sync_enabled() -> bool:
    return bool(github_sync_config()["enabled"])


def _fetch_from_github(cfg: dict[str, str]) -> dict[str, str] | None:
    """Read my_watchlist.json directly from GitHub repository."""
    url = f"https://api.github.com/repos/{cfg['repo']}/contents/{cfg['path']}"
    headers = {
        "Authorization": f"Bearer {cfg['token']}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    try:
        r = requests.get(url, headers=headers, params={"ref": cfg["branch"]}, timeout=8)
        if r.status_code != 200:
            return None
        content_b64 = (r.json() or {}).get("content", "")
        if not content_b64:
            return None
        raw = base64.b64decode(content_b64).decode("utf-8")
        data = json.loads(raw)
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if str(k).strip()}
    except Exception:
        return None
    return None


def _push_to_github(watchlist: dict[str, str], cfg: dict[str, str]) -> tuple[bool, str]:
    """Commit updated my_watchlist.json to GitHub via Contents API."""
    url = f"https://api.github.com/repos/{cfg['repo']}/contents/{cfg['path']}"
    headers = {
        "Authorization": f"Bearer {cfg['token']}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    # Look up current file SHA (required by GitHub API when updating an existing file)
    sha: str | None = None
    try:
        r_get = requests.get(url, headers=headers, params={"ref": cfg["branch"]}, timeout=8)
        if r_get.status_code == 200:
            sha = (r_get.json() or {}).get("sha")
        elif r_get.status_code not in (404,):
            return False, f"讀取 GitHub 失敗（HTTP {r_get.status_code}）"
    except Exception as exc:
        return False, f"連線 GitHub 失敗：{str(exc)[:80]}"

    payload_text = json.dumps(watchlist, ensure_ascii=False, indent=2) + "\n"
    body: dict[str, Any] = {
        "message": "chore: sync my_watchlist.json from Streamlit Dashboard",
        "content": base64.b64encode(payload_text.encode("utf-8")).decode("ascii"),
        "branch": cfg["branch"],
    }
    if sha:
        body["sha"] = sha

    try:
        r_put = requests.put(url, headers=headers, json=body, timeout=10)
        if r_put.status_code in (200, 201):
            return True, "已自動同步至 GitHub（Telegram 定時推播將自動更新）"
        err_msg = ""
        try:
            err_msg = str((r_put.json() or {}).get("message", ""))[:80]
        except Exception:
            pass
        return False, f"同步 GitHub 失敗（HTTP {r_put.status_code}：{err_msg}）"
    except Exception as exc:
        return False, f"寫入 GitHub 失敗：{str(exc)[:80]}"


def load_my_watchlist() -> dict[str, str]:
    """Load custom watchlist: prefer GitHub when sync is configured, else local JSON."""
    cfg = github_sync_config()
    if cfg["enabled"]:
        remote = _fetch_from_github(cfg)
        if remote is not None:
            # Mirror locally if writable
            try:
                STORE_PATH.write_text(
                    json.dumps(remote, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except OSError:
                pass
            return remote

    if not STORE_PATH.exists():
        try:
            STORE_PATH.write_text(
                json.dumps(DEFAULT_MY_WATCHLIST, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass
        return dict(DEFAULT_MY_WATCHLIST)

    try:
        data = json.loads(STORE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if str(k).strip()}
    except Exception:
        pass
    return dict(DEFAULT_MY_WATCHLIST)


def save_my_watchlist(watchlist: dict[str, str], allow_github_push: bool = True) -> tuple[bool, str]:
    """
    Save watchlist locally and auto-sync to GitHub if enabled and authorized.
    When ADMIN_PIN is configured, callers must pass allow_github_push=True only
    after the admin has unlocked sync, keeping guest edits strictly session-local.
    """
    cfg = github_sync_config()
    if cfg["enabled"]:
        if not allow_github_push:
            return False, "🔒 訪客模式：變更僅套用於本次瀏覽，未修改雲端清單"
        try:
            STORE_PATH.write_text(
                json.dumps(watchlist, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass
        return _push_to_github(watchlist, cfg)

    try:
        STORE_PATH.write_text(
            json.dumps(watchlist, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
    return False, ""
