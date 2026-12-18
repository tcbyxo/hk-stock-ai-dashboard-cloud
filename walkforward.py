"""
walkforward.py - Walk-forward (rolling / expanding) out-of-sample backtest.
Includes binomial test to verify whether accuracy significantly beats random guess.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRADING_DAYS = 252


@dataclass
class WFParams:
    min_train: int = 400        # Minimum training samples
    test_size: int = 60         # Out-of-sample test trading days per fold
    window: str | int = "expanding"  # "expanding" or rolling window size
    horizon: int = 1            # Prediction horizon (trading days)
    model: str = "Logistic Regression"
    cost: float = 0.0013        # Transaction cost per position change
    prob_threshold: float = 0.5
    purge: int | None = None    # Embargo rows dropped at end of train set (default = horizon)


def make_model(kind: str):
    if kind == "Logistic Regression":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=0.5, max_iter=2000))
    return RandomForestClassifier(n_estimators=400, max_depth=4, min_samples_leaf=20,
                                  class_weight="balanced", random_state=42, n_jobs=-1)


def _train_slice(data: pd.DataFrame, end: int, p: WFParams) -> pd.DataFrame:
    purge = p.purge if p.purge is not None else p.horizon
    hi = max(0, end - purge)
    lo = 0 if p.window == "expanding" else max(0, hi - int(p.window))
    return data.iloc[lo:hi]


def walk_forward(data: pd.DataFrame, p: WFParams,
                 prob_override=None) -> dict:
    """
    data 需含 FEATURES 欄位 + 'fwd_ret' + 'y'
    prob_override: 可傳入自訂 function(X)->prob，方便測試 blending 效果
    回傳 dict：folds / oos / stats / curve
    """
    n = len(data)
    if n < p.min_train + p.test_size:
        return {"error": f"數據不足：需要至少 {p.min_train + p.test_size} 列，"
                         f"目前只有 {n} 列。請加長數據範圍。"}

    folds, oos_probs, oos_idx = [], [], []

    for s in range(p.min_train, n - p.test_size + 1, p.test_size):
        e = min(s + p.test_size, n)
        train, test = _train_slice(data, s, p), data.iloc[s:e]

        if len(train) < 100 or test["y"].nunique() < 1:
            continue

        model = make_model(p.model)
        model.fit(train[FEATURES_LOCAL], train["y"].astype(int))

        if prob_override is not None:
            prob = np.asarray(prob_override(model, test[FEATURES_LOCAL]), dtype=float)
        else:
            prob = model.predict_proba(test[FEATURES_LOCAL])[:, 1]

        y = test["y"].astype(int).values
        pred = (prob > p.prob_threshold).astype(int)

        folds.append({
            "起始": test.index[0].date(),
            "結束": test.index[-1].date(),
            "天數": len(test),
            "訓練樣本": len(train),
            "準確率": accuracy_score(y, pred),
            "平均機率": float(np.mean(prob)),
            "實際升比例": float(np.mean(y)),
        })
        oos_probs.append(prob)
        oos_idx.append(test.index)

    if not folds:
        return {"error": "所有 fold 都失敗（可能係數據太短或類別單一）"}

    oos = pd.DataFrame({
        "prob": np.concatenate(oos_probs),
        "pred": (np.concatenate(oos_probs) > p.prob_threshold).astype(int),
        "y": np.concatenate([data.loc[i, "y"].astype(int).values for i in oos_idx]),
        "fwd_ret": np.concatenate([data.loc[i, "fwd_ret"].values for i in oos_idx]),
    }, index=oos_idx[0].append(oos_idx[1:]) if len(oos_idx) > 1 else oos_idx[0])
    oos = oos[~oos.index.duplicated(keep="first")]

    return {
        "folds": pd.DataFrame(folds),
        "oos": oos,
        "stats": summarize_oos(oos, p),
        "curve": equity_curve(oos, p),
        "params": p,
    }


def summarize_oos(oos: pd.DataFrame, p: WFParams) -> dict:
    y, prob, pred, ret = oos["y"].values, oos["prob"].values, oos["pred"].values, oos["fwd_ret"].values

    acc = accuracy_score(y, pred)
    wins = int((pred == y).sum())
    n = len(y)

    # 二項檢定：準確率係唔係顯著好過 random（50%）
    try:
        pval = float(stats.binomtest(wins, n, 0.5, alternative="greater").pvalue)
    except Exception:
        pval = float("nan")

    # AUC / Brier
    try:
        auc = float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else float("nan")
    except Exception:
        auc = float("nan")
    try:
        brier = float(brier_score_loss(y, prob))
    except Exception:
        brier = float("nan")

    # 策略
    pos = pd.Series(pred, index=oos.index)
    turn = pos.diff().abs().fillna(1)
    strat = pos * oos["fwd_ret"] - turn * p.cost
    bh = oos["fwd_ret"]

    def _sharpe(r):
        sd = r.std()
        return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0

    eq = curve_from(strat)
    return {
        "OOS 天數": n,
        "準確率": float(acc),
        "隨機期望": 0.5,
        "_binom_p_value": pval,
        "顯著性": "顯著好過 random" if pval == pval and pval < 0.05 else "唔顯著（同 random 無統計差異）",
        "AUC": auc,
        "Brier": brier,
        "策略累計回報": float(eq.iloc[-1] - 1),
        "BuyHold 回報": float((1 + bh.fillna(0)).prod() - 1),
        "策略 Sharpe": _sharpe(strat),
        "BuyHold Sharpe": _sharpe(bh),
        "最大回撤": float((eq / eq.cummax() - 1).min()),
        "換倉次數": int(turn.sum()),
        "持倉勝率": float((ret[pos.values == 1] > 0).mean()) if (pos == 1).any() else float("nan"),
    }


def curve_from(ret: pd.Series) -> pd.Series:
    return (1 + ret.fillna(0)).cumprod()


def equity_curve(oos: pd.DataFrame, p: WFParams) -> pd.DataFrame:
    pos = pd.Series(oos["pred"].values, index=oos.index)
    turn = pos.diff().abs().fillna(1)
    strat = pos * oos["fwd_ret"] - turn * p.cost
    return pd.DataFrame({
        "策略": curve_from(strat),
        "BuyHold": curve_from(oos["fwd_ret"]),
        "Always-Long (50%)": curve_from(oos["fwd_ret"] * 0.5),
    })


FEATURES_LOCAL = [
    "ret_1", "ret_2", "ret_5", "ret_20",
    "vol_10", "vol_20",
    "ma_5_20", "ma_20_60", "ma_20_bias",
    "rsi_14", "macd_hist", "bb_pctb", "vol_z", "hl_range",
]