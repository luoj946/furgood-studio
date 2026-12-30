"""Engine 2 (Fast): Multi-Task Pawpularity & 12-Attribute Photo Diagnostics (ONNX Client-Side).

1. Pre-resizes all 9,912 Pawpularity photos ONCE into data/paw_224.npy (uint8 memmap)
   using 8 threads (~20s) to eliminate per-epoch JPEG decoding overhead (~30x faster).
2. Evaluates Mean, 12-Flag Ridge, and 12-Flag HGB baselines on 5-Fold StratifiedKFold.
3. Trains MobileNetV3-Large-100 multi-task vision model (Pawpularity + 12 composition flags)
   across all 5 folds on RTX 4060 with AMP FP16.
4. Exports browser-ready FP32 + dynamic INT8 ONNX (~4.5 MB), verifies numerical parity
   and single-image CPU inference latency, and saves models/engine2_metrics.json.
"""

import gc
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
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

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "petfinder-pawpularity-score"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_NPY = ROOT / "data" / "paw_224.npy"

META_COLS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def build_or_load_cache(df: pd.DataFrame) -> np.ndarray:
    if CACHE_NPY.is_file() and CACHE_NPY.stat().st_size == len(df) * 224 * 224 * 3 + 128:
        print(f"Using cached {CACHE_NPY.name}", flush=True)
        return np.load(CACHE_NPY, mmap_mode="r")
    t0 = time.time()
    img_dir = DATA_DIR / "train"
    ids = df["Id"].values
    arr = np.empty((len(ids), 224, 224, 3), dtype=np.uint8)

    def load_one(i):
        p = img_dir / f"{ids[i]}.jpg"
        with Image.open(p) as im:
            im = im.convert("RGB").resize((224, 224), Image.BILINEAR)
            arr[i] = np.asarray(im, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(load_one, range(len(ids))))
    np.save(CACHE_NPY, arr)
    print(f"Built {CACHE_NPY.name} ({arr.shape}) in {time.time()-t0:.1f}s", flush=True)
    del arr
    gc.collect()
    return np.load(CACHE_NPY, mmap_mode="r")


class FastPawDataset(Dataset):
    def __init__(self, imgs_mmap, indices, targets, metas, is_train=False):
        self.imgs = imgs_mmap
        self.indices = indices
        self.targets = targets
        self.metas = metas
        self.is_train = is_train

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        # Copy contiguous uint8 slice -> float tensor CHW
        arr = np.array(self.imgs[idx], copy=True)
        if self.is_train and np.random.rand() < 0.5:
            arr = arr[:, ::-1, :].copy()
        x = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        if self.is_train:
            # Fast mild brightness/contrast jitter on tensor
            b = 1.0 + (np.random.rand() - 0.5) * 0.16
            x.mul_(b).clamp_(0.0, 1.0)
        x.sub_(MEAN).div_(STD)
        y = np.empty(13, dtype=np.float32)
        y[0] = self.targets[idx]
        y[1:] = self.metas[idx]
        return x, torch.from_numpy(y)


def reg_metrics(y_true, y_pred):
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "pearson_r": round(float(pearsonr(y_true, y_pred)[0]), 4),
        "spearman_rho": round(float(spearmanr(y_true, y_pred)[0]), 4),
    }


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Engine 2 (Fast) on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    df = pd.read_csv(DATA_DIR / "train.csv")
    imgs_mmap = build_or_load_cache(df)

    y_paw = df["Pawpularity"].values.astype(np.float64)
    y_paw_01 = (y_paw / 100.0).astype(np.float32)
    y_meta = df[META_COLS].values.astype(np.float32)
    bins = pd.qcut(df["Pawpularity"], q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(df, bins))

    # Tabular baselines
    oof_mean = np.zeros(len(df))
    oof_ridge = np.zeros(len(df))
    oof_hgb = np.zeros(len(df))
    for fold, (tr, va) in enumerate(splits):
        oof_mean[va] = y_paw[tr].mean()
        oof_ridge[va] = Ridge(alpha=10.0).fit(y_meta[tr], y_paw[tr]).predict(y_meta[va])
        oof_hgb[va] = HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15, random_state=42 + fold).fit(y_meta[tr], y_paw[tr]).predict(y_meta[va])

    print(f"Baselines | Mean={reg_metrics(y_paw, oof_mean)['rmse']:.4f} | Ridge={reg_metrics(y_paw, oof_ridge)['rmse']:.4f} | HGB={reg_metrics(y_paw, oof_hgb)['rmse']:.4f}", flush=True)

    oof_vis_paw = np.zeros(len(df), dtype=np.float64)
    oof_vis_meta = np.zeros((len(df), len(META_COLS)), dtype=np.float64)
    fold_rmses = []
    best_overall_rmse = 999.0
    best_state_path = MODELS_DIR / "engine2_best_fold.pt"

    epochs = 7
    batch_size = 64
    bce = nn.BCEWithLogitsLoss()

    for fold, (tr, va) in enumerate(splits):
        ft0 = time.time()
        tr_ds = FastPawDataset(imgs_mmap, tr, y_paw_01, y_meta, is_train=True)
        va_ds = FastPawDataset(imgs_mmap, va, y_paw_01, y_meta, is_train=False)
        tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

        model = timm.create_model("mobilenetv3_large_100", pretrained=True, num_classes=13, drop_rate=0.25).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=2e-2)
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
                    loss = bce(logits[:, 0], yb[:, 0]) + 0.25 * bce(logits[:, 1:], yb[:, 1:])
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
    print(f"\n=== ENGINE 2 OOF VISION RESULTS (5-Fold, N={len(df)}) ===", flush=True)
    print(f"  MobileNetV3-Large: RMSE={vis_metrics['rmse']:.4f} | MAE={vis_metrics['mae']:.4f} | r={vis_metrics['pearson_r']:.4f} | rho={vis_metrics['spearman_rho']:.4f}", flush=True)

    attr_aucs = {col: round(float(roc_auc_score(y_meta[:, i], oof_vis_meta[:, i])), 4) for i, col in enumerate(META_COLS)}
    print(f"  12-Attribute Mean ROC-AUC: {np.mean(list(attr_aucs.values())):.4f}", flush=True)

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

    # Export ONNX FP32 + INT8
    export_model = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=13).eval()
    export_model.load_state_dict(torch.load(best_state_path, map_location="cpu", weights_only=True))
    dummy_in = torch.randn(1, 3, 224, 224)
    onnx_fp32 = MODELS_DIR / "engine2_pawpularity.onnx"
    torch.onnx.export(
        export_model, dummy_in, str(onnx_fp32), opset_version=14, dynamo=False,
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )
    with torch.no_grad():
        pt_out = export_model(dummy_in).numpy()
    sess = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"image": dummy_in.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    t_lat = time.perf_counter()
    for _ in range(20):
        sess.run(None, {"image": dummy_in.numpy()})
    avg_ms = (time.perf_counter() - t_lat) / 20.0 * 1000.0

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
        print(f"ONNX Q8: {q8_info}", flush=True)
    except Exception as e:
        print("Q8 skipped:", e, flush=True)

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
    print(f"ALL DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
