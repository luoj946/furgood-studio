"""Engine 3: Sponsor-Pool Bot & Click-Farm Safeguards Benchmark (Realistic Overlap).

Documented synthetic traffic benchmark (20,000 engagement & sponsor-matching
sessions over 21 days) with realistic distribution overlap:
  - 76% regular humans
  - 12% shared-WiFi / fast-mobile humans (office/campus NAT, short dwell -> breaks naive rules!)
  - 5% headless script bots
  - 4% stealthy residential-proxy click farms (mimic human dwell & scroll)
  - 3% sponsor-matching replay abusers
Evaluated on strict temporal split (Days 1-14 train, Days 15-21 test).
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def generate_documented_sessions(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = rng.integers(1, 22, size=n)
    archetype = rng.choice(
        ["human_regular", "human_nat_mobile", "headless_bot", "stealth_click_farm", "match_replay"],
        size=n,
        p=[0.76, 0.12, 0.05, 0.04, 0.03],
    )
    rows = []
    for i in range(n):
        a = archetype[i]
        if a == "human_regular":
            dwell = float(np.clip(rng.lognormal(3.6, 0.75), 3.0, 480.0))
            ptr_events = int(rng.poisson(36))
            scroll_depth = float(np.clip(rng.beta(3.5, 2.2), 0.05, 1.0))
            sess_per_subnet_1h = int(rng.choice([1, 1, 1, 2, 2, 3, 4, 5]))
            inter_action_std = float(np.clip(rng.gamma(2.5, 0.7), 0.05, 12.0))
            same_pet_burst_5m = int(rng.choice([1, 1, 1, 2, 2, 3]))
            honeypot_hit = int(rng.random() < 0.003)
            uploaded_photo = int(rng.random() < 0.40)
            rm_match_claim = float(rng.choice([5.0, 10.0, 15.0, 30.0], p=[0.45, 0.30, 0.18, 0.07]))
            is_abuse = 0
        elif a == "human_nat_mobile":
            dwell = float(np.clip(rng.lognormal(2.2, 0.65), 1.8, 90.0))
            ptr_events = int(rng.poisson(8))
            scroll_depth = float(np.clip(rng.beta(1.8, 2.8), 0.02, 0.95))
            sess_per_subnet_1h = int(rng.integers(4, 18))
            inter_action_std = float(np.clip(rng.gamma(1.6, 0.45), 0.04, 6.0))
            same_pet_burst_5m = int(rng.integers(1, 6))
            honeypot_hit = int(rng.random() < 0.008)
            uploaded_photo = int(rng.random() < 0.28)
            rm_match_claim = float(rng.choice([5.0, 10.0, 15.0, 30.0], p=[0.50, 0.28, 0.16, 0.06]))
            is_abuse = 0
        elif a == "headless_bot":
            dwell = float(np.clip(rng.exponential(2.5), 0.2, 20.0))
            ptr_events = int(rng.poisson(2.5))
            scroll_depth = float(np.clip(rng.beta(0.8, 4.0), 0.0, 0.65))
            sess_per_subnet_1h = int(rng.integers(6, 45))
            inter_action_std = float(np.clip(rng.exponential(0.18), 0.01, 1.8))
            same_pet_burst_5m = int(rng.integers(3, 25))
            honeypot_hit = int(rng.random() < 0.42)
            uploaded_photo = int(rng.random() < 0.04)
            rm_match_claim = float(rng.choice([5.0, 10.0, 15.0], p=[0.5, 0.3, 0.2]))
            is_abuse = 1
        elif a == "stealth_click_farm":
            dwell = float(np.clip(rng.normal(18.0, 9.0), 2.5, 70.0))
            ptr_events = int(rng.poisson(14))
            scroll_depth = float(np.clip(rng.beta(2.0, 2.5), 0.05, 0.90))
            sess_per_subnet_1h = int(rng.integers(3, 18))
            inter_action_std = float(np.clip(rng.gamma(1.3, 0.30), 0.02, 3.0))
            same_pet_burst_5m = int(rng.integers(2, 12))
            honeypot_hit = int(rng.random() < 0.04)
            uploaded_photo = int(rng.random() < 0.10)
            rm_match_claim = float(rng.choice([5.0, 10.0, 15.0, 30.0], p=[0.30, 0.30, 0.25, 0.15]))
            is_abuse = 1
        else:  # match_replay
            dwell = float(np.clip(rng.normal(24.0, 12.0), 2.0, 90.0))
            ptr_events = int(rng.poisson(16))
            scroll_depth = float(np.clip(rng.beta(2.2, 2.4), 0.05, 0.92))
            sess_per_subnet_1h = int(rng.integers(3, 16))
            inter_action_std = float(np.clip(rng.gamma(1.4, 0.35), 0.03, 3.5))
            same_pet_burst_5m = int(rng.integers(4, 16))
            honeypot_hit = int(rng.random() < 0.03)
            uploaded_photo = int(rng.random() < 0.16)
            rm_match_claim = float(rng.choice([15.0, 30.0], p=[0.4, 0.6]))
            is_abuse = 1
        rows.append((
            days[i], a, dwell, ptr_events, scroll_depth, sess_per_subnet_1h,
            inter_action_std, same_pet_burst_5m, honeypot_hit, uploaded_photo,
            rm_match_claim, is_abuse,
        ))
    cols = [
        "day", "archetype", "dwell_sec", "ptr_events", "scroll_depth",
        "sess_per_subnet_1h", "inter_action_std", "same_pet_burst_5m",
        "honeypot_hit", "uploaded_photo", "rm_match_claim", "is_abuse",
    ]
    return pd.DataFrame(rows, columns=cols)


def eval_detector(y_true, scores, rm_claims, archetypes, target_recall=0.90):
    roc = float(roc_auc_score(y_true, scores))
    pr = float(average_precision_score(y_true, scores))
    prec, rec, thr = precision_recall_curve(y_true, scores)
    valid = np.where(rec[:-1] >= target_recall)[0]
    best_thr = float(thr[valid[-1]]) if len(valid) > 0 else float(np.median(scores))
    preds = (scores >= best_thr).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fpr = fp / max(1, fp + tn)
    nat_mask = archetypes == "human_nat_mobile"
    nat_fpr = float(preds[nat_mask].mean()) if nat_mask.sum() > 0 else 0.0
    total_fraud_rm = float(rm_claims[y_true == 1].sum())
    blocked_fraud_rm = float(rm_claims[(y_true == 1) & (preds == 1)].sum())
    return {
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "threshold": round(best_thr, 4),
        "bot_recall": round(tp / max(1, tp + fn), 4),
        "human_fpr": round(fpr, 4),
        "nat_mobile_human_fpr": round(nat_fpr, 4),
        "precision": round(tp / max(1, tp + fp), 4),
        "sponsor_pool_leakage_prevented_pct": round(blocked_fraud_rm / max(1e-6, total_fraud_rm) * 100.0, 2),
    }


def main():
    t0 = time.time()
    df = generate_documented_sessions(20000, seed=42)
    feat_cols = [
        "dwell_sec", "ptr_events", "scroll_depth", "sess_per_subnet_1h",
        "inter_action_std", "same_pet_burst_5m", "honeypot_hit", "uploaded_photo",
    ]
    tr = df["day"] <= 14
    te = df["day"] > 14
    X_tr, y_tr = df.loc[tr, feat_cols].values, df.loc[tr, "is_abuse"].values
    X_te, y_te = df.loc[te, feat_cols].values, df.loc[te, "is_abuse"].values
    rm_te = df.loc[te, "rm_match_claim"].values
    arch_te = df.loc[te, "archetype"].values

    rule_score = (
        (df.loc[te, "honeypot_hit"].values * 3.0)
        + (df.loc[te, "dwell_sec"].values < 4.0).astype(float) * 1.5
        + (df.loc[te, "sess_per_subnet_1h"].values >= 6).astype(float) * 1.5
        + (df.loc[te, "same_pet_burst_5m"].values >= 4).astype(float) * 1.5
        + (df.loc[te, "ptr_events"].values <= 5).astype(float) * 1.0
    )

    iso = IsolationForest(n_estimators=150, contamination=0.12, random_state=42).fit(X_tr)
    iso_score = -iso.decision_function(X_te)

    sc = StandardScaler().fit(X_tr)
    lr = LogisticRegression(C=1.0, max_iter=500).fit(sc.transform(X_tr), y_tr)
    lr_score = lr.predict_proba(sc.transform(X_te))[:, 1]

    hgb = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=31, random_state=42).fit(X_tr, y_tr)
    hgb_score = hgb.predict_proba(X_te)[:, 1]

    results = {
        "rule_only_baseline": eval_detector(y_te, rule_score, rm_te, arch_te),
        "isolation_forest_unsupervised": eval_detector(y_te, iso_score, rm_te, arch_te),
        "logistic_edge_scorer": eval_detector(y_te, lr_score, rm_te, arch_te),
        "hgb_full_antifraud": eval_detector(y_te, hgb_score, rm_te, arch_te),
    }

    print("=== ENGINE 3: ANTI-ABUSE BENCHMARK (Realistic Overlap, Days 15-21 Test) ===")
    for k, v in results.items():
        print(f"  {k:30s} | AUC={v['roc_auc']:.4f} | PR={v['pr_auc']:.4f} | Recall={v['bot_recall']:.3f} | HumanFPR={v['human_fpr']:.4f} (NAT={v['nat_mobile_human_fpr']:.3f}) | PoolSaved={v['sponsor_pool_leakage_prevented_pct']:.1f}%")

    client_cfg = {
        "features": feat_cols,
        "mean": [round(float(v), 6) for v in sc.mean_],
        "scale": [round(float(v), 6) for v in sc.scale_],
        "coef": [round(float(v), 6) for v in lr.coef_[0]],
        "intercept": round(float(lr.intercept_[0]), 6),
        "flag_threshold": results["logistic_edge_scorer"]["threshold"],
    }
    with open(MODELS_DIR / "engine3_client.json", "w", encoding="utf-8") as f:
        json.dump(client_cfg, f, indent=2)

    report = {
        "data_note": "Documented synthetic benchmark with realistic NAT/mobile human overlap & stealth residential click farms (20,000 sessions over 21 days)",
        "split": "Temporal split: Days 1-14 train, Days 15-21 test",
        "n_train": int(tr.sum()),
        "n_test": int(te.sum()),
        "models": results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(MODELS_DIR / "engine3_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved realistic engine3_metrics.json & engine3_client.json in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
