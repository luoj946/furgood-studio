"""Engine 2: Multi-Task Pawpularity & 12-Attribute Photo Diagnostics (ONNX Client-Side).

Trains MobileNetV3-Large-100 on all 9,912 PetFinder Pawpularity photos with
5-Fold StratifiedKFold validation, comparing against Mean & 12-Flag Tabular
baselines, computing per-attribute ROC-AUC across all 12 photo diagnostics,
and exporting a verified browser-ready ONNX model for $0.00 inference cost.
"""

import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "petfinder-pawpularity-score"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

META_COLS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PawDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, tfm):
        self.ids = df["Id"].values
        self.targets = (df["Pawpularity"].values / 100.0).astype(np.float32)
        self.meta = df[META_COLS].values.astype(np.float32)
        self.img_dir = img_dir
        self.tfm = tfm

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        p = self.img_dir / f"{self.ids[idx]}.jpg"
        with Image.open(p) as im:
            im = im.convert("RGB")
            x = self.tfm(im)
        y = np.concatenate(([self.targets[idx]], self.meta[idx]))
        return x, torch.from_numpy(y)


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Engine 2 starting on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    df = pd.read_csv(DATA_DIR / "train.csv")
    img_dir = DATA_DIR / "train"
    y_paw = df["Pawpularity"].values.astype(np.float64)
    y_meta = df[META_COLS].values.astype(np.float64)
    bins = pd.qcut(df["Pawpularity"], q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(df, bins))

    # --- Baselines (Tabular-only) ---
    oof_mean = np.zeros(len(df))
    oof_ridge = np.zeros(len(df))
    oof_hgb = np.zeros(len(df))
    for fold, (tr, va) in enumerate(splits):
        oof_mean[va] = y_paw[tr].mean()
        oof_ridge[va] = Ridge(alpha=10.0).fit(y_meta[tr], y_paw[tr]).predict(y_meta[va])
        oof_hgb[va] = HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15, random_state=42 + fold).fit(y_meta[tr], y_paw[tr]).predict(y_meta[va])

    def reg_metrics(y_true, y_pred):
        return {
            "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
            "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
            "pearson_r": round(float(pearsonr(y_true, y_pred)[0]), 4),
            "spearman_rho": round(float(spearmanr(y_true, y_pred)[0]), 4),
        }

    print(f"Baseline Mean:  RMSE={reg_metrics(y_paw, oof_mean)['rmse']:.4f}")
    print(f"Baseline Ridge: RMSE={reg_metrics(y_paw, oof_ridge)['rmse']:.4f}")
    print(f"Baseline HGB:   RMSE={reg_metrics(y_paw, oof_hgb)['rmse']:.4f}")

    # --- Vision Multi-Task 5-Fold Training ---
    train_tfm = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.82, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    oof_vis_paw = np.zeros(len(df), dtype=np.float64)
    oof_vis_meta = np.zeros((len(df), len(META_COLS)), dtype=np.float64)
    fold_rmses = []
    best_overall_rmse = 999.0
    best_state_path = MODELS_DIR / "engine2_best_fold.pt"

    epochs = 5
    batch_size = 64
    bce = nn.BCEWithLogitsLoss()

    for fold, (tr, va) in enumerate(splits):
        ft0 = time.time()
        tr_ds = PawDataset(df.iloc[tr], img_dir, train_tfm)
        va_ds = PawDataset(df.iloc[va], img_dir, val_tfm)
        tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

        model = timm.create_model("mobilenetv3_large_100", pretrained=True, num_classes=13, drop_rate=0.2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

        best_fold_rmse = 999.0
        best_fold_preds = None
        best_fold_meta = None
        best_fold_state = None

        for ep in range(epochs):
            model.train()
            for xb, yb in tr_dl:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    logits = model(xb)
                    loss_paw = bce(logits[:, 0], yb[:, 0])
                    loss_meta = bce(logits[:, 1:], yb[:, 1:])
                    loss = loss_paw + 0.25 * loss_meta
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

            model.eval()
            va_preds, va_metas = [], []
            with torch.no_grad():
                for xb, _ in va_dl:
                    xb = xb.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                        probs = torch.sigmoid(model(xb))
                    va_preds.append((probs[:, 0] * 100.0).cpu().numpy())
                    va_metas.append(probs[:, 1:].cpu().numpy())
            va_preds = np.concatenate(va_preds)
            va_metas = np.concatenate(va_metas, axis=0)
            ep_rmse = float(root_mean_squared_error(y_paw[va], va_preds))
            if ep_rmse < best_fold_rmse:
                best_fold_rmse = ep_rmse
                best_fold_preds = va_preds
                best_fold_meta = va_metas
                best_fold_state = {k: v.cpu() for k, v in model.state_dict().items()}

        oof_vis_paw[va] = best_fold_preds
        oof_vis_meta[va] = best_fold_meta
        fold_rmses.append(round(best_fold_rmse, 4))
        print(f"Fold {fold} done in {time.time()-ft0:.1f}s | best_val_RMSE={best_fold_rmse:.4f}", flush=True)

        if best_fold_rmse < best_overall_rmse:
            best_overall_rmse = best_fold_rmse
            torch.save(best_fold_state, best_state_path)

        del model, opt, sched, tr_dl, va_dl, best_fold_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    vis_metrics = reg_metrics(y_paw, oof_vis_paw)
    print(f"\n=== ENGINE 2 OOF VISION RESULTS (5-Fold, N={len(df)}) ===")
    print(f"  Vision MobileNetV3-Large: RMSE={vis_metrics['rmse']:.4f} | MAE={vis_metrics['mae']:.4f} | r={vis_metrics['pearson_r']:.4f} | rho={vis_metrics['spearman_rho']:.4f}")
    print(f"  Gain over Tabular Ridge:  -{reg_metrics(y_paw, oof_ridge)['rmse'] - vis_metrics['rmse']:.4f} RMSE")

    # Per-attribute ROC-AUC
    attr_aucs = {}
    for i, col in enumerate(META_COLS):
        attr_aucs[col] = round(float(roc_auc_score(y_meta[:, i], oof_vis_meta[:, i])), 4)
    print("  12-Attribute Mean ROC-AUC:", round(float(np.mean(list(attr_aucs.values()))), 4))
    for k, v in attr_aucs.items():
        print(f"    {k:15s}: AUC={v:.4f}")

    # Honest Error Analysis
    err_analysis = {}
    for label, mask in [
        ("Low Pawpularity (<25)", y_paw < 25),
        ("Mid Pawpularity (25-50)", (y_paw >= 25) & (y_paw <= 50)),
        ("High Pawpularity (>50)", y_paw > 50),
        ("Blurry Photos (Blur=1)", df["Blur"].values == 1),
        ("Sharp Photos (Blur=0)", df["Blur"].values == 0),
        ("Group Photos (Group=1)", df["Group"].values == 1),
    ]:
        err_analysis[label] = {
            "n": int(mask.sum()),
            "mean_true": round(float(y_paw[mask].mean()), 2),
            "mean_pred": round(float(oof_vis_paw[mask].mean()), 2),
            "rmse": round(float(root_mean_squared_error(y_paw[mask], oof_vis_paw[mask])), 4),
        }

    # --- Export Best Fold Model to ONNX & Verify ---
    export_model = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=13).eval()
    export_model.load_state_dict(torch.load(best_state_path, map_location="cpu", weights_only=True))
    dummy_in = torch.randn(1, 3, 224, 224)
    onnx_fp32 = MODELS_DIR / "engine2_pawpularity.onnx"
    torch.onnx.export(
        export_model,
        dummy_in,
        str(onnx_fp32),
        opset_version=14,
        dynamo=False,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )

    # Verify ONNX vs PyTorch numerical parity & benchmark CPU latency
    with torch.no_grad():
        pt_out = export_model(dummy_in).numpy()
    sess = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"image": dummy_in.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    # Latency benchmark (20 runs)
    t_lat = time.perf_counter()
    for _ in range(20):
        sess.run(None, {"image": dummy_in.numpy()})
    avg_ms = (time.perf_counter() - t_lat) / 20.0 * 1000.0

    # Dynamic INT8 quantization for ultra-small browser download (~4.5 MB)
    onnx_q8 = MODELS_DIR / "engine2_pawpularity_q8.onnx"
    q8_info = None
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(onnx_fp32), str(onnx_q8), weight_type=QuantType.QUInt8)
        sess_q8 = ort.InferenceSession(str(onnx_q8), providers=["CPUExecutionProvider"])
        q8_out = sess_q8.run(None, {"image": dummy_in.numpy()})[0]
        t_q = time.perf_counter()
        for _ in range(20):
            sess_q8.run(None, {"image": dummy_in.numpy()})
        q8_ms = (time.perf_counter() - t_q) / 20.0 * 1000.0
        q8_info = {
            "path": onnx_q8.name,
            "size_mb": round(onnx_q8.stat().st_size / 1e6, 2),
            "max_logit_diff_vs_fp32": round(float(np.max(np.abs(pt_out - q8_out))), 4),
            "cpu_latency_ms": round(q8_ms, 2),
        }
        print(f"ONNX Q8 exported: {q8_info}")
    except Exception as e:
        print("Q8 quantization skipped:", e)

    report = {
        "n_images": int(len(df)),
        "cv_scheme": "StratifiedKFold(n_splits=5, 10-bin Pawpularity)",
        "backbone": "mobilenetv3_large_100 (multi-task: Pawpularity + 12 composition flags)",
        "baselines": {
            "mean_predictor": reg_metrics(y_paw, oof_mean),
            "tabular_12flags_ridge": reg_metrics(y_paw, oof_ridge),
            "tabular_12flags_hgb": reg_metrics(y_paw, oof_hgb),
        },
        "engine2_vision_oof": vis_metrics,
        "fold_rmses": fold_rmses,
        "attribute_roc_auc": attr_aucs,
        "attribute_mean_roc_auc": round(float(np.mean(list(attr_aucs.values()))), 4),
        "error_analysis": err_analysis,
        "onnx_fp32": {
            "path": onnx_fp32.name,
            "size_mb": round(onnx_fp32.stat().st_size / 1e6, 2),
            "max_diff_vs_pytorch": round(max_diff, 6),
            "cpu_latency_ms": round(avg_ms, 2),
        },
        "onnx_q8": q8_info,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(MODELS_DIR / "engine2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved engine2_metrics.json + ONNX in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
