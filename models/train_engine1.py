"""Engine 1: Adoption Urgency & Fair Care-Fund Calibration Model.

Trains on PetFinder.my Adoption Prediction (14,993 profiles) with strict
GroupKFold(RescuerID) validation to eliminate rescuer-level data leakage.
Outputs calibrated P(no_adoption_100d), Sponsor-Matching Lift @ Top-20%,
honest subgroup error analysis, and a lightweight client-side JSON scorer
for zero-server-cost browser deployment.
"""

import json
import math
import os
import pickle
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import IsotonicRegression
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MEDICAL_RE = re.compile(
    r"\b(injur|sick|vet|clinic|surgery|wound|blind|deaf|parvo|mange|tick|flea|fractur|tumor|amput|disabled|handicap|medical|treat|medic)\w*",
    re.IGNORECASE,
)
URGENT_RE = re.compile(
    r"\b(urgent|emergenc|abandon|stray|street|drain|dump|rescued|help|desperate|foster|shelter|pound|dbkl)\w*",
    re.IGNORECASE,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> list:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            out.append({
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": cnt,
                "mean_pred": round(float(y_prob[mask].mean()), 4),
                "mean_true": round(float(y_true[mask].mean()), 4),
            })
    return out


def load_sentiment_from_zip(zip_path: Path) -> dict:
    sent_map = {}
    if not zip_path.is_file():
        return sent_map
    prefix = "petfinder-adoption-prediction/train_sentiment/"
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if name.startswith(prefix) and name.endswith(".json"):
                pet_id = name[len(prefix):-5]
                try:
                    obj = json.loads(zf.read(name))
                    ds = obj.get("documentSentiment", {})
                    sent_map[pet_id] = (
                        float(ds.get("score", 0.0)),
                        float(ds.get("magnitude", 0.0)),
                        len(obj.get("sentences", [])),
                    )
                except Exception:
                    pass
    return sent_map


def estimate_fair_care_fund_rm(row: pd.Series, p_no_adopt: float) -> float:
    """Auditable Malaysian shelter care-fund estimate (MYR / RM)."""
    is_dog = int(row["Type"]) == 1
    base_monthly = 110.0 if is_dog else 75.0
    # Expected extra shelter months scales with calibrated P(no_adopt_100d)
    expected_months = 1.0 + 3.5 * p_no_adopt
    care = base_monthly * expected_months
    # One-time medical gaps (Malaysian NGO clinic rates)
    if int(row["Vaccinated"]) != 1:
        care += 45.0
    if int(row["Dewormed"]) != 1:
        care += 15.0
    if int(row["Sterilized"]) != 1:
        care += 150.0 if is_dog else 100.0
    if int(row["Health"]) == 2:
        care += 180.0
    elif int(row["Health"]) == 3:
        care += 550.0
    # Round to nearest RM 5, clamp to reasonable micro-campaign range
    return float(np.clip(round(care / 5.0) * 5.0, 50.0, 1500.0))


def build_features(df: pd.DataFrame, sent_map: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["Type"] = df["Type"].astype(int)
    out["Age"] = df["Age"].clip(0, 240).astype(float)
    out["log_age"] = np.log1p(out["Age"])
    out["is_puppy_kitten"] = (out["Age"] <= 3).astype(int)
    out["is_adult"] = (out["Age"] >= 12).astype(int)
    out["is_mixed_breed"] = ((df["Breed1"] == 307) | (df["Breed2"] > 0)).astype(int)
    out["Breed1"] = df["Breed1"].astype(int)
    out["Breed2_present"] = (df["Breed2"] > 0).astype(int)
    out["Gender"] = df["Gender"].astype(int)
    out["Color1"] = df["Color1"].astype(int)
    out["n_colors"] = (
        (df["Color1"] > 0).astype(int)
        + (df["Color2"] > 0).astype(int)
        + (df["Color3"] > 0).astype(int)
    )
    out["MaturitySize"] = df["MaturitySize"].astype(int)
    out["FurLength"] = df["FurLength"].astype(int)
    out["Vaccinated"] = df["Vaccinated"].astype(int)
    out["Dewormed"] = df["Dewormed"].astype(int)
    out["Sterilized"] = df["Sterilized"].astype(int)
    out["Health"] = df["Health"].astype(int)
    out["care_gap_count"] = (
        (df["Vaccinated"] != 1).astype(int)
        + (df["Dewormed"] != 1).astype(int)
        + (df["Sterilized"] != 1).astype(int)
        + (df["Health"] > 1).astype(int)
    )
    out["Quantity"] = df["Quantity"].clip(1, 20).astype(int)
    out["log_qty"] = np.log1p(out["Quantity"])
    out["Fee"] = df["Fee"].clip(0, 3000).astype(float)
    out["has_fee"] = (out["Fee"] > 0).astype(int)
    out["State"] = df["State"].astype(int)
    out["PhotoAmt"] = df["PhotoAmt"].clip(0, 30).astype(float)
    out["no_photo"] = (out["PhotoAmt"] == 0).astype(int)
    out["VideoAmt"] = df["VideoAmt"].clip(0, 10).astype(float)

    names = df["Name"].fillna("").astype(str).str.strip()
    out["has_name"] = ((names.str.len() >= 2) & (~names.str.lower().isin(["no name", "noname", "none", "unknown"]))).astype(int)

    desc = df["Description"].fillna("").astype(str)
    out["desc_len"] = desc.str.len().clip(0, 5000).astype(float)
    out["log_desc_len"] = np.log1p(out["desc_len"])
    out["desc_words"] = desc.str.split().str.len().clip(0, 1000).astype(float)
    out["desc_exclam"] = desc.str.count("!").clip(0, 20).astype(float)
    out["has_medical_kw"] = desc.apply(lambda s: 1 if MEDICAL_RE.search(s) else 0)
    out["has_urgent_kw"] = desc.apply(lambda s: 1 if URGENT_RE.search(s) else 0)

    # Sentiment features from official Google NLP JSONs (0.0 fallback if missing)
    s_score, s_mag, s_sent = [], [], []
    for pid in df["PetID"]:
        v = sent_map.get(pid)
        if v is None:
            s_score.append(0.0)
            s_mag.append(0.0)
            s_sent.append(0.0)
        else:
            s_score.append(v[0])
            s_mag.append(v[1])
            s_sent.append(float(v[2]))
    out["sent_score"] = s_score
    out["sent_magnitude"] = s_mag
    out["sent_sentences"] = s_sent
    return out


def eval_preds(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    base_rate = float(y_true.mean())
    top20_n = max(1, int(round(0.20 * len(y_true))))
    top20_idx = np.argsort(-p)[:top20_n]
    top20_prec = float(y_true[top20_idx].mean())
    top20_recall = float(y_true[top20_idx].sum() / max(1, y_true.sum()))
    top10_n = max(1, int(round(0.10 * len(y_true))))
    top10_idx = np.argsort(-p)[:top10_n]
    top10_prec = float(y_true[top10_idx].mean())
    return {
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        "pr_auc": round(float(average_precision_score(y_true, p)), 4),
        "log_loss": round(float(log_loss(y_true, p)), 4),
        "brier": round(float(brier_score_loss(y_true, p)), 4),
        "ece": round(compute_ece(y_true, p), 4),
        "top20_precision": round(top20_prec, 4),
        "top20_recall": round(top20_recall, 4),
        "top20_lift": round(top20_prec / base_rate, 3),
        "top10_precision": round(top10_prec, 4),
        "top10_lift": round(top10_prec / base_rate, 3),
    }


def main():
    t0 = time.time()
    csv_path = DATA_DIR / "petfinder-adoption-prediction/train/train.csv"
    zip_path = DATA_DIR / "petfinder-ai-fur-good.zip"
    df = pd.read_csv(csv_path)
    sent_map = load_sentiment_from_zip(zip_path)
    print(f"Loaded {len(df)} profiles, {len(sent_map)} sentiment JSONs in {time.time()-t0:.1f}s")

    X = build_features(df, sent_map)
    y = (df["AdoptionSpeed"] == 4).astype(int).values
    groups = df["RescuerID"].values
    desc_series = df["Description"].fillna("").astype(str).values

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X, y, groups))

    # OOF predictions for 4 models
    oof_dummy = np.zeros(len(df))
    oof_lr = np.zeros(len(df))
    oof_hgb = np.zeros(len(df))
    oof_tfidf = np.zeros(len(df))
    oof_full_raw = np.zeros(len(df))
    oof_full_cal = np.zeros(len(df))

    cat_cols = ["Breed1", "Color1", "State"]
    cat_mask = [c in cat_cols for c in X.columns]

    for fold, (tr, va) in enumerate(splits):
        # 1. Dummy baseline
        dm = DummyClassifier(strategy="prior").fit(X.iloc[tr], y[tr])
        oof_dummy[va] = dm.predict_proba(X.iloc[va])[:, 1]

        # 2. Logistic Regression baseline (scaled numeric)
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.5))
        lr.fit(X.iloc[tr], y[tr])
        oof_lr[va] = lr.predict_proba(X.iloc[va])[:, 1]

        # 3. HGB on structured + text stats
        hgb = HistGradientBoostingClassifier(
            max_iter=350,
            learning_rate=0.04,
            max_leaf_nodes=31,
            min_samples_leaf=40,
            l2_regularization=2.0,
            categorical_features=cat_mask,
            random_state=42 + fold,
        )
        hgb.fit(X.iloc[tr], y[tr])
        oof_hgb[va] = hgb.predict_proba(X.iloc[va])[:, 1]

        # 4. Out-of-fold TF-IDF Logistic on Description (strictly fit on fold train)
        vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
        X_tr_txt = vec.fit_transform(desc_series[tr])
        X_va_txt = vec.transform(desc_series[va])
        txt_clf = LogisticRegression(C=0.6, max_iter=500)
        txt_clf.fit(X_tr_txt, y[tr])
        oof_tfidf[va] = txt_clf.predict_proba(X_va_txt)[:, 1]

        # Blend HGB (0.82) + TF-IDF (0.18)
        oof_full_raw[va] = 0.82 * oof_hgb[va] + 0.18 * oof_tfidf[va]

    # Out-of-fold Isotonic Calibration (strictly fit on other 4 folds to avoid calibration overfit)
    for fold, (tr, va) in enumerate(splits):
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof_full_raw[tr], y[tr])
        oof_full_cal[va] = iso.transform(oof_full_raw[va])

    results = {
        "dummy_prior": eval_preds(y, oof_dummy),
        "logistic_tabular": eval_preds(y, oof_lr),
        "hgb_tabular_stats": eval_preds(y, oof_hgb),
        "tfidf_text_only": eval_preds(y, oof_tfidf),
        "engine1_blend_raw": eval_preds(y, oof_full_raw),
        "engine1_calibrated": eval_preds(y, oof_full_cal),
    }

    print("\n=== ENGINE 1: 5-FOLD GroupKFold(RescuerID) RESULTS ===")
    for k, v in results.items():
        print(f"  {k:22s} | AUC={v['roc_auc']:.4f} | PR={v['pr_auc']:.4f} | Brier={v['brier']:.4f} | ECE={v['ece']:.4f} | Top20%Lift={v['top20_lift']:.2f}x (P={v['top20_precision']:.3f})")

    # Honest Subgroup Error Analysis
    rescuer_counts = df["RescuerID"].map(df["RescuerID"].value_counts())
    subgroups = {}
    for name, mask in [
        ("Dogs", df["Type"] == 1),
        ("Cats", df["Type"] == 2),
        ("Young (<=3m)", df["Age"] <= 3),
        ("Juvenile (4-11m)", (df["Age"] >= 4) & (df["Age"] <= 11)),
        ("Adult (>=12m)", df["Age"] >= 12),
        ("Individual Rescuer (1-3 pets)", rescuer_counts <= 3),
        ("Mid Shelter (4-25 pets)", (rescuer_counts >= 4) & (rescuer_counts <= 25)),
        ("Large Shelter (>25 pets)", rescuer_counts > 25),
        ("Injured/Sick (Health>1)", df["Health"] > 1),
    ]:
        m = mask.values
        if m.sum() >= 30 and y[m].sum() >= 5:
            subgroups[name] = {
                "n": int(m.sum()),
                "pos_rate": round(float(y[m].mean()), 4),
                "roc_auc": round(float(roc_auc_score(y[m], oof_full_cal[m])), 4),
                "brier": round(float(brier_score_loss(y[m], oof_full_cal[m])), 4),
                "ece": round(compute_ece(y[m], oof_full_cal[m]), 4),
            }

    print("\n=== SUBGROUP ERROR ANALYSIS ===")
    for name, s in subgroups.items():
        print(f"  {name:30s} | n={s['n']:5d} | pos={s['pos_rate']:.3f} | AUC={s['roc_auc']:.4f} | ECE={s['ece']:.4f}")

    # Fit final full-data HGB + TF-IDF + Calibrator & compute permutation importance on Fold 0
    tr0, va0 = splits[0]
    hgb_imp = HistGradientBoostingClassifier(
        max_iter=350, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=2.0, categorical_features=cat_mask, random_state=42
    ).fit(X.iloc[tr0], y[tr0])
    perm = permutation_importance(hgb_imp, X.iloc[va0], y[va0], scoring="roc_auc", n_repeats=5, random_state=42)
    top_feats = sorted(
        [(col, round(float(m), 5)) for col, m in zip(X.columns, perm.importances_mean)],
        key=lambda x: -x[1],
    )[:15]
    print("\n=== TOP 15 PERMUTATION IMPORTANCES (Fold 0 Val) ===")
    for col, imp in top_feats:
        print(f"  {col:20s}: +{imp:.5f} AUC")

    # Train compact client-side logistic + nonlinear basis scorer for $0.00 browser inference
    client_cols = [
        "Type", "log_age", "is_puppy_kitten", "is_adult", "is_mixed_breed",
        "Gender", "n_colors", "MaturitySize", "FurLength",
        "Vaccinated", "Dewormed", "Sterilized", "Health", "care_gap_count",
        "log_qty", "has_fee", "PhotoAmt", "no_photo", "VideoAmt",
        "has_name", "log_desc_len", "has_medical_kw", "has_urgent_kw",
    ]
    oof_client = np.zeros(len(df))
    for fold, (tr, va) in enumerate(splits):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X.iloc[tr][client_cols])
        Xva = sc.transform(X.iloc[va][client_cols])
        clf = LogisticRegression(C=0.5, max_iter=500).fit(Xtr, y[tr])
        oof_client[va] = clf.predict_proba(Xva)[:, 1]
    client_eval = eval_preds(y, oof_client)
    print(f"\nCLIENT-SIDE ZERO-COST SCORER (23 features): AUC={client_eval['roc_auc']:.4f} | Brier={client_eval['brier']:.4f} | ECE={client_eval['ece']:.4f} | Top20%Lift={client_eval['top20_lift']:.2f}x")

    # Fit final client scorer on all data and export JSON
    sc_full = StandardScaler().fit(X[client_cols])
    clf_full = LogisticRegression(C=0.5, max_iter=500).fit(sc_full.transform(X[client_cols]), y)
    client_export = {
        "model_type": "standardized_logistic_v1",
        "features": client_cols,
        "mean": [round(float(v), 6) for v in sc_full.mean_],
        "scale": [round(float(v), 6) for v in sc_full.scale_],
        "coef": [round(float(v), 6) for v in clf_full.coef_[0]],
        "intercept": round(float(clf_full.intercept_[0]), 6),
        "cv_metrics": client_eval,
        "top20_threshold": round(float(np.quantile(oof_client, 0.80)), 4),
    }
    with open(MODELS_DIR / "engine1_client.json", "w", encoding="utf-8") as f:
        json.dump(client_export, f, indent=2)

    # Save full production models
    hgb_final = HistGradientBoostingClassifier(
        max_iter=350, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=2.0, categorical_features=cat_mask, random_state=42
    ).fit(X, y)
    vec_final = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=5, sublinear_tf=True)
    X_txt_all = vec_final.fit_transform(desc_series)
    txt_final = LogisticRegression(C=0.6, max_iter=500).fit(X_txt_all, y)
    iso_final = IsotonicRegression(out_of_bounds="clip").fit(oof_full_raw, y)

    with open(MODELS_DIR / "engine1_full.pkl", "wb") as f:
        pickle.dump({"hgb": hgb_final, "tfidf": vec_final, "txt_clf": txt_final, "iso": iso_final, "cols": list(X.columns)}, f)

    # Compute care-fund summary across dataset
    care_funds = np.array([estimate_fair_care_fund_rm(df.iloc[i], oof_full_cal[i]) for i in range(len(df))])
    metrics_report = {
        "n_profiles": int(len(df)),
        "n_rescuers": int(df["RescuerID"].nunique()),
        "positive_rate_no_adopt_100d": round(float(y.mean()), 4),
        "cv_scheme": "GroupKFold(n_splits=5, group=RescuerID)",
        "models": results,
        "client_zero_cost_scorer": client_eval,
        "reliability_bins_calibrated": reliability_bins(y, oof_full_cal),
        "subgroups": subgroups,
        "top_permutation_importances": top_feats,
        "care_fund_rm_summary": {
            "median_rm": float(np.median(care_funds)),
            "mean_rm": round(float(np.mean(care_funds)), 2),
            "p90_rm": float(np.quantile(care_funds, 0.90)),
            "top20_risk_mean_rm": round(float(care_funds[oof_full_cal >= np.quantile(oof_full_cal, 0.80)].mean()), 2),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(MODELS_DIR / "engine1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved engine1_metrics.json, engine1_client.json, engine1_full.pkl in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
