"""
magnitude_llm.py — LLM 解讀層
後端：Ollama / LM Studio / 任何 OpenAI 相容端點（含 Magnitude app 若它有對外 port）

重要：此層不提升預測準確率。LLM 冇實時報價，只根據你餵俾佢嘅數字作解讀。
"""
from __future__ import annotations

import json
import os
import re
from typing import Optional

import requests
import streamlit as st

PRESETS = {
    "LM Studio（本機 / Tunnel）": {
        "kind": "openai",
        "base": os.getenv("LMSTUDIO_BASE", "http://127.0.0.1:1234/v1"),
    },
    "Ollama（本機 / Tunnel）": {
        "kind": "ollama",
        "base": os.getenv("OLLAMA_BASE", "http://127.0.0.1:11434"),
    },
    "Groq（雲端免費）": {
        "kind": "openai",
        "base": "https://api.groq.com/openai/v1",
    },
    "OpenRouter（雲端免費）": {
        "kind": "openai",
        "base": "https://openrouter.ai/api/v1",
    },
    "自訂 Local / OpenAI 端點": {
        "kind": "openai",
        "base": os.getenv("CUSTOM_LLM_BASE", "http://127.0.0.1:8000/v1"),
    },
}
DEFAULT_OLLAMA = PRESETS["Ollama（本機 / Tunnel）"]["base"]
DEFAULT_OPENAI = PRESETS["LM Studio（本機 / Tunnel）"]["base"]

SYSTEM_PROMPT = """你係港股量化數據解讀助手。規則：
1. 你冇即時報價。所有數字必須以 User 提供嘅 data 為準，嚴禁編造或引用訓練数据。
2. 如果數據不足、互相矛盾、或你無法判断，p_up 必須填 0.5，confidence 填 30 或以下。
3. 唔好講投資建議、唔好講免責聲明、唔好長篇大論。
4. 只輸出 JSON。唔好加 ```json 標記，唔好加任何其他文字。

格式：
{
  "p_up": 0.0 至 1.0 之間數字,
  "bias": "看升|看跌|中性",
  "confidence": 0 至 100 整數,
  "drivers": ["最多3條，每條20字內"],
  "risks": ["最多3條，每條20字內"],
  "summary": "40字內中文總結"
}"""


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by reasoning models."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    # Handle unclosed <think> tag if model was cut off mid-thought
    if "<think>" in cleaned.lower():
        parts = re.split(r"<think>", cleaned, maxsplit=1, flags=re.I)
        cleaned = parts[0] if parts[0].strip() else parts[-1]
    return cleaned.strip()


def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None
    cleaned = _strip_thinking(text)
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.M).strip()

    # Scan for all valid JSON objects and prefer the last one (final answer after any preamble)
    decoder = json.JSONDecoder()
    found: list[dict] = []
    idx = 0
    while idx < len(cleaned):
        pos = cleaned.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(cleaned, pos)
            if isinstance(obj, dict):
                found.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = pos + 1
    return found[-1] if found else None


def _candidate_bases(base_url: str, kind: str) -> list[str]:
    """Generate normalized candidate URLs (handles missing /v1 and Windows localhost IPv6)."""
    raw = base_url.strip().rstrip("/")
    if not raw:
        return []
    cands = [raw]
    if kind != "ollama" and not raw.endswith("/v1"):
        cands.append(f"{raw}/v1")
    # On Windows, 'localhost' may resolve to IPv6 ::1 while LM Studio listens on IPv4 127.0.0.1
    expanded = []
    for u in cands:
        if u not in expanded:
            expanded.append(u)
        if "://localhost" in u:
            alt = u.replace("://localhost", "://127.0.0.1", 1)
            if alt not in expanded:
                expanded.append(alt)
    return expanded


def probe_endpoint(
    base_url: str, kind: str, api_key: str = ""
) -> tuple[bool, list[str], str, str]:
    """
    Probe local/remote LLM server without caching failures.
    Returns (ok, models, resolved_base_url, status_message).
    """
    candidates = _candidate_bases(base_url, kind)
    if not candidates:
        return False, [], base_url, "請輸入有效的 Base URL"

    last_err = ""
    for base in candidates:
        try:
            if kind == "ollama":
                r = requests.get(f"{base}/api/tags", timeout=5)
                r.raise_for_status()
                models = sorted(
                    m["name"] for m in (r.json().get("models") or []) if m.get("name")
                )
            else:
                headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                r = requests.get(f"{base}/models", timeout=5, headers=headers)
                r.raise_for_status()
                data = r.json().get("data") or []
                models = sorted(m["id"] for m in data if m.get("id"))

            if models:
                return True, models, base, f"連線成功（偵測到 {len(models)} 個模型）"
            return (
                False,
                [],
                base,
                f"已連到 {base}，但未偵測到已載入的模型 — 請先在 LM Studio 載入一個模型",
            )
        except Exception as exc:
            last_err = str(exc)

    return (
        False,
        [],
        base_url.rstrip("/"),
        f"連唔到 {base_url}（請確認 Server 已啟動及 Port 正確）。詳細：{last_err[:120]}",
    )


def list_models(base_url: str, kind: str, api_key: str = "") -> list[str]:
    _, models, _, _ = probe_endpoint(base_url, kind, api_key)
    return models


def ping(base_url: str, kind: str, api_key: str = "") -> tuple[bool, str]:
    ok, _, _, msg = probe_endpoint(base_url, kind, api_key)
    return ok, msg


def _call_ollama(base, model, messages, temp) -> tuple[str, str]:
    r = requests.post(
        f"{base.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temp, "num_predict": 1500},
        },
        timeout=300,
    )
    r.raise_for_status()
    msg = r.json().get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("thinking") or msg.get("reasoning") or "")
    return content, reasoning


def _call_openai(base, key, model, messages, temp) -> tuple[str, str]:
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    r = requests.post(
        f"{base.rstrip('/')}/chat/completions",
        headers=headers,
        json={
            "model": model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": 1500,
        },
        timeout=300,
    )
    r.raise_for_status()
    choice = (r.json().get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    return content, reasoning


def build_context(ticker, name, horizon, quant: dict, headlines: list[str],
                  ml_prob: float, oos_acc: float | None) -> str:
    lines = [
        f"股票：{name} ({ticker})",
        f"預測期：未來 {horizon} 個交易日",
        "",
        "=== 量化數據（唯一可信來源）===",
        f"- ML 模型上升機率：{ml_prob:.1%}",
    ]
    if oos_acc is not None:
        lines.append(f"- ML 模型樣本外準確率：{oos_acc:.1%}")
    for k, v in quant.items():
        lines.append(f"- {k}: {v}")

    if headlines:
        lines += ["", "=== 新聞標題（可能過時或無關，未必對應本股）==="]
        lines += [f"- {h}" for h in headlines[:12]]
    else:
        lines += ["", "=== 新聞標題：無。請勿假設有新聞存在。==="]

    lines += ["", "根據以上數據輸出 JSON。不確定就 p_up=0.5, confidence<=30。"]
    return "\n".join(lines)


def analyze_with_llm(base_url: str, kind: str, api_key: str, model: str,
                     context: str, temperature: float = 0.1) -> dict:
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": context}]
    content, reasoning = (
        _call_ollama(base_url, model, messages, temperature)
        if kind == "ollama"
        else _call_openai(base_url, api_key, model, messages, temperature)
    )

    raw_combined = content.strip() or reasoning.strip()
    if not raw_combined:
        return {
            "ok": False,
            "error": "模型回傳空白內容（可能係模型仍在載入或上下文長度不足）",
            "raw": "",
            "reasoning": "",
        }

    # Try parsing JSON from content first, then fallback to reasoning if content was empty
    parsed = _extract_json(content) or _extract_json(reasoning)
    if parsed is None:
        # Fallback: show model's plain-text analysis instead of failing with nothing
        clean_text = _strip_thinking(raw_combined) or raw_combined
        return {
            "ok": True,
            "fallback_text": True,
            "p_up": 0.5,
            "confidence": 30.0,
            "bias": "文字解讀",
            "drivers": [],
            "risks": [],
            "summary": clean_text[:1500],
            "raw": raw_combined[:1500],
            "reasoning": reasoning[:1500],
            "model": model,
        }

    def _f(v, d):
        try:
            return float(v)
        except (TypeError, ValueError):
            return d

    return {
        "ok": True,
        "fallback_text": False,
        "p_up": max(0.0, min(1.0, _f(parsed.get("p_up"), 0.5))),
        "confidence": max(0.0, min(100.0, _f(parsed.get("confidence"), 30.0))),
        "bias": str(parsed.get("bias", "中性"))[:10],
        "drivers": [str(x)[:80] for x in (parsed.get("drivers") or [])][:3],
        "risks": [str(x)[:80] for x in (parsed.get("risks") or [])][:3],
        "summary": str(parsed.get("summary", ""))[:300],
        "raw": raw_combined[:1500],
        "reasoning": reasoning[:1500],
        "model": model,
    }


def blend(ml_prob: float, llm: Optional[dict], weight: float) -> float:
    """混合 ML 機率同 LLM 意見。weight = LLM 佔比上限 (0-1)。"""
    if not llm or not llm.get("ok"):
        return ml_prob
    w = weight * (llm["confidence"] / 100.0)     # 低信心自動折減
    return (1 - w) * ml_prob + w * llm["p_up"]