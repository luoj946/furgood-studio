"""Engine 2 v2: Dual-Teacher (Swin-Base + ConvNeXt-Base) Embedding Stack
+ Knowledge-Distilled Dual-Head Browser ONNX (Pawpularity + 12 Attrs + 64-dim Shelter-Twin Embedding).

Strict 5-Fold StratifiedKFold (same splits as v1: random_state=42, 10-bin Pawpularity).
"""

import gc
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "petfinder-pawpularity-score"
MODELS_DIR = ROOT / "models"
APP_DIR = ROOT / "app"
CACHE_NPY = ROOT / "data" / "paw_224.npy"

META_COLS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def rmse(yt, yp):
    return float(np.sqrt(np.mean((np.asarray(yt, dtype=np.float64) - np.asarray(yp, dtype=np.float64)) ** 2)))


def reg_metrics(yt, yp):
    return {
        "rmse": round(rmse(yt, yp), 4),
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "pearson_r": round(float(pearsonr(yt, yp)[0]), 4),
        "spearman_rho": round(float(spearmanr(yt, yp)[0]), 4),
    }


@torch.no_grad()
def extract_backbone_embeddings(model_name: str, imgs_mmap: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    t0 = time.time()
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device).eval()
    n = len(imgs_mmap)
    feats_list = []
    mean_d = MEAN.to(device)
    std_d = STD.to(device)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        arr = np.array(imgs_mmap[start:end], copy=True)
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device, non_blocking=True).float().div_(255.0)
        x = (x - mean_d) / std_d
        x_flip = torch.flip(x, dims=[3])
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            f1 = model(x)
            f2 = model(x_flip)
            f = 0.5 * (f1 + f2)
        feats_list.append(f.float().cpu().numpy())

    out = np.concatenate(feats_list, axis=0).astype(np.float32)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Extracted {model_name}: {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


class DistillStudentNet(nn.Module):
    """Lightweight MobileNetV3-Large dual-head student for browser ONNX WASM:
      - logits: [B, 13] (Pawpularity + 12 composition diagnostics)
      - embedding: [B, 64] L2-normalized semantic vector for Shelter-Twin cosine matching
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model("mobilenetv3_large_100", pretrained=pretrained, num_classes=0, drop_rate=0.2)
        with torch.no_grad():
            in_dim = int(self.backbone(torch.zeros(1, 3, 224, 224)).shape[1])
        self.head_logits = nn.Linear(in_dim, 13)
        self.head_emb = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.Hardswish(),
            nn.Linear(256, 64),
        )

    def forward(self, x):
        feat = self.backbone(x)
        logits = self.head_logits(feat)
        emb = F.normalize(self.head_emb(feat), p=2, dim=1)
        return logits, emb


class DistillDataset(Dataset):
    def __init__(self, imgs_mmap, indices, y_paw_01, t_paw_01, y_meta, t_meta, t_emb64, is_train=False):
        self.imgs = imgs_mmap
        self.indices = indices
        self.y_paw_01 = y_paw_01
        self.t_paw_01 = t_paw_01
        self.y_meta = y_meta
        self.t_meta = t_meta
        self.t_emb64 = t_emb64
        self.is_train = is_train
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        arr = np.array(self.imgs[idx], copy=True)
        if self.is_train and np.random.rand() < 0.5:
            arr = arr[:, ::-1, :].copy()
        x = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
        if self.is_train:
            b = 1.0 + (np.random.rand() - 0.5) * 0.16
            x.mul_(b).clamp_(0.0, 1.0)
        x.sub_(self.mean).div_(self.std)
        gt = np.empty(13, dtype=np.float32)
        gt[0] = self.y_paw_01[idx]
        gt[1:] = self.y_meta[idx]
        soft = np.empty(13, dtype=np.float32)
        soft[0] = self.t_paw_01[idx]
        soft[1:] = self.t_meta[idx]
        return x, torch.from_numpy(gt), torch.from_numpy(soft), torch.from_numpy(self.t_emb64[idx])


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Engine 2 v2 (Dual-Teacher + Knowledge Distillation) on {device}", flush=True)

    df = pd.read_csv(DATA_DIR / "train.csv")
    imgs_mmap = np.load(CACHE_NPY, mmap_mode="r")
    y_paw = df["Pawpularity"].values.astype(np.float64)
    y_paw_01 = (y_paw / 100.0).astype(np.float32)
    y_meta = df[META_COLS].values.astype(np.float32)

    bins = pd.qcut(df["Pawpularity"], q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(df, bins))

    # 1. Extract Swin-Base + ConvNeXt-Base frozen embeddings (cached to data/ for fast reruns)
    swin_cache = ROOT / "data" / "emb_swin_base.npy"
    conv_cache = ROOT / "data" / "emb_convnext_base.npy"
    if swin_cache.is_file():
        emb_swin = np.load(swin_cache)
        print(f"Loaded cached {swin_cache.name} {emb_swin.shape}", flush=True)
    else:
        emb_swin = extract_backbone_embeddings("swin_base_patch4_window7_224.ms_in22k_ft_in1k", imgs_mmap, device)
        np.save(swin_cache, emb_swin)

    if conv_cache.is_file():
        emb_conv = np.load(conv_cache)
        print(f"Loaded cached {conv_cache.name} {emb_conv.shape}", flush=True)
    else:
        emb_conv = extract_backbone_embeddings("convnext_base.fb_in22k_ft_in1k", imgs_mmap, device)
        np.save(conv_cache, emb_conv)

    # 2. Strict 5-Fold OOF Teacher Models (cached to data/teacher_oof_v2.npz)
    teacher_cache = ROOT / "data" / "teacher_oof_v2.npz"
    X_dual = np.hstack([emb_swin, emb_conv, y_meta]).astype(np.float32)
    X_vis_only = np.hstack([emb_swin, emb_conv]).astype(np.float32)

    if teacher_cache.is_file():
        tc = np.load(teacher_cache)
        oof_swin_ridge = tc["oof_swin_ridge"]
        oof_conv_ridge = tc["oof_conv_ridge"]
        oof_dual_ridge = tc["oof_dual_ridge"]
        oof_dual_svr = tc["oof_dual_svr"]
        oof_teacher_meta = tc["oof_teacher_meta"]
        print("Loaded cached teacher_oof_v2.npz", flush=True)
    else:
        oof_swin_ridge = np.zeros(len(df))
        oof_conv_ridge = np.zeros(len(df))
        oof_dual_ridge = np.zeros(len(df))
        oof_dual_svr = np.zeros(len(df))
        oof_teacher_meta = np.zeros((len(df), len(META_COLS)), dtype=np.float32)

        for fold, (tr, va) in enumerate(splits):
            # Swin Ridge
            sc_s = StandardScaler().fit(emb_swin[tr])
            oof_swin_ridge[va] = np.clip(Ridge(alpha=3000.0).fit(sc_s.transform(emb_swin[tr]), y_paw[tr]).predict(sc_s.transform(emb_swin[va])), 1.0, 100.0)

            # ConvNeXt Ridge
            sc_c = StandardScaler().fit(emb_conv[tr])
            oof_conv_ridge[va] = np.clip(Ridge(alpha=3000.0).fit(sc_c.transform(emb_conv[tr]), y_paw[tr]).predict(sc_c.transform(emb_conv[va])), 1.0, 100.0)

            # Dual-Teacher Ridge + RBF SVR
            sc_d = StandardScaler().fit(X_dual[tr])
            Xtr_d, Xva_d = sc_d.transform(X_dual[tr]), sc_d.transform(X_dual[va])
            oof_dual_ridge[va] = np.clip(Ridge(alpha=6000.0).fit(Xtr_d, y_paw[tr]).predict(Xva_d), 1.0, 100.0)
            svr = SVR(C=15.0, epsilon=0.5, kernel="rbf", cache_size=2000)
            svr.fit(Xtr_d, y_paw[tr])
            oof_dual_svr[va] = np.clip(svr.predict(Xva_d), 1.0, 100.0)

            # Teacher 12-attribute soft targets (visual only -> no flag leakage!)
            sc_v = StandardScaler().fit(X_vis_only[tr])
            Xtr_v, Xva_v = sc_v.transform(X_vis_only[tr]), sc_v.transform(X_vis_only[va])
            for j in range(len(META_COLS)):
                clf = LogisticRegression(C=0.05, max_iter=300)
                clf.fit(Xtr_v, y_meta[tr, j].astype(int))
                oof_teacher_meta[va, j] = clf.predict_proba(Xva_v)[:, 1]
            print(f"Teacher Fold {fold} done | Dual-SVR RMSE={rmse(y_paw[va], oof_dual_svr[va]):.4f}", flush=True)
        np.savez_compressed(
            teacher_cache,
            oof_swin_ridge=oof_swin_ridge,
            oof_conv_ridge=oof_conv_ridge,
            oof_dual_ridge=oof_dual_ridge,
            oof_dual_svr=oof_dual_svr,
            oof_teacher_meta=oof_teacher_meta,
        )

    oof_teacher_blend = 0.35 * oof_dual_ridge + 0.65 * oof_dual_svr
    m_swin = reg_metrics(y_paw, oof_swin_ridge)
    m_conv = reg_metrics(y_paw, oof_conv_ridge)
    m_dual_r = reg_metrics(y_paw, oof_dual_ridge)
    m_dual_s = reg_metrics(y_paw, oof_dual_svr)
    m_teacher = reg_metrics(y_paw, oof_teacher_blend)
    teacher_attr_aucs = {col: round(float(roc_auc_score(y_meta[:, i], oof_teacher_meta[:, i])), 4) for i, col in enumerate(META_COLS)}

    print("\n=== DUAL-TEACHER 5-FOLD OOF RESULTS ===", flush=True)
    print(f"  Swin-Base Ridge:          RMSE={m_swin['rmse']:.4f} | r={m_swin['pearson_r']:.4f}", flush=True)
    print(f"  ConvNeXt-Base Ridge:      RMSE={m_conv['rmse']:.4f} | r={m_conv['pearson_r']:.4f}", flush=True)
    print(f"  Dual-Teacher Ridge:       RMSE={m_dual_r['rmse']:.4f} | r={m_dual_r['pearson_r']:.4f}", flush=True)
    print(f"  Dual-Teacher RBF-SVR:     RMSE={m_dual_s['rmse']:.4f} | r={m_dual_s['pearson_r']:.4f}", flush=True)
    print(f"  Dual-Teacher Blend:       RMSE={m_teacher['rmse']:.4f} | r={m_teacher['pearson_r']:.4f} | 12-Attr AUC={np.mean(list(teacher_attr_aucs.values())):.4f}", flush=True)

    # 3. Build 64-dim L2-normalized semantic target embeddings via PCA on Dual-Teacher visual features
    sc_all = StandardScaler().fit(X_vis_only)
    pca64 = PCA(n_components=64, random_state=42).fit_transform(sc_all.transform(X_vis_only)).astype(np.float32)
    norms = np.linalg.norm(pca64, axis=1, keepdims=True) + 1e-8
    t_emb64 = (pca64 / norms).astype(np.float32)
    t_paw_01 = (oof_teacher_blend / 100.0).astype(np.float32)

    # 4. Knowledge Distillation into Browser MobileNetV3-Large Dual-Head Student (5 Folds, 6 epochs/fold)
    oof_stu_paw = np.zeros(len(df), dtype=np.float64)
    oof_stu_meta = np.zeros((len(df), len(META_COLS)), dtype=np.float64)
    oof_stu_cos = []
    fold_stu_rmses = []
    best_overall_rmse = 999.0
    best_state_path = MODELS_DIR / "engine2_v2_distill_best.pt"

    epochs = 6
    batch_size = 64
    bce = nn.BCEWithLogitsLoss()

    for fold, (tr, va) in enumerate(splits):
        ft0 = time.time()
        tr_ds = DistillDataset(imgs_mmap, tr, y_paw_01, t_paw_01, y_meta, oof_teacher_meta, t_emb64, is_train=True)
        va_ds = DistillDataset(imgs_mmap, va, y_paw_01, t_paw_01, y_meta, oof_teacher_meta, t_emb64, is_train=False)
        tr_dl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        va_dl = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

        model = DistillStudentNet(pretrained=True).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

        best_f_rmse = 999.0
        best_f_preds, best_f_meta, best_f_cos, best_f_state = None, None, None, None

        for ep in range(epochs):
            model.train()
            for xb, gt, soft, te64 in tr_dl:
                xb = xb.to(device, non_blocking=True)
                gt = gt.to(device, non_blocking=True)
                soft = soft.to(device, non_blocking=True)
                te64 = te64.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    logits, emb = model(xb)
                    loss_paw = 0.35 * bce(logits[:, 0], gt[:, 0]) + 0.65 * bce(logits[:, 0], soft[:, 0])
                    loss_attr = 0.50 * bce(logits[:, 1:], gt[:, 1:]) + 0.50 * bce(logits[:, 1:], soft[:, 1:])
                    loss_emb = (1.0 - (emb * te64).sum(dim=1)).mean()
                    loss = loss_paw + 0.30 * loss_attr + 0.40 * loss_emb
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

            model.eval()
            vp, vm, vc = [], [], []
            with torch.no_grad():
                for xb, _, _, te64 in va_dl:
                    xb = xb.to(device, non_blocking=True)
                    te64 = te64.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                        logits, emb = model(xb)
                        probs = torch.sigmoid(logits)
                        cos = (emb * te64).sum(dim=1)
                    vp.append((probs[:, 0] * 100.0).cpu().numpy())
                    vm.append(probs[:, 1:].cpu().numpy())
                    vc.append(cos.cpu().numpy())
            vp = np.concatenate(vp)
            vm = np.concatenate(vm, axis=0)
            vc = np.concatenate(vc)
            ep_rmse = rmse(y_paw[va], vp)
            if ep_rmse < best_f_rmse:
                best_f_rmse = ep_rmse
                best_f_preds = vp
                best_f_meta = vm
                best_f_cos = float(vc.mean())
                best_f_state = {k: v.cpu() for k, v in model.state_dict().items()}

        oof_stu_paw[va] = best_f_preds
        oof_stu_meta[va] = best_f_meta
        oof_stu_cos.append(best_f_cos)
        fold_stu_rmses.append(round(best_f_rmse, 4))
        print(f"Student Fold {fold} done in {time.time()-ft0:.1f}s | RMSE={best_f_rmse:.4f} | EmbCos={best_f_cos:.4f}", flush=True)

        if best_f_rmse < best_overall_rmse:
            best_overall_rmse = best_f_rmse
            torch.save(best_f_state, best_state_path)

        del model, opt, sched, tr_dl, va_dl, best_f_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    stu_metrics = reg_metrics(y_paw, oof_stu_paw)
    stu_attr_aucs = {col: round(float(roc_auc_score(y_meta[:, i], oof_stu_meta[:, i])), 4) for i, col in enumerate(META_COLS)}
    print("\n=== DISTILLED BROWSER STUDENT (5-Fold OOF) ===", flush=True)
    print(f"  Distilled MobileNetV3-Large: RMSE={stu_metrics['rmse']:.4f} (vs v1 20.2346) | r={stu_metrics['pearson_r']:.4f} | 12-Attr AUC={np.mean(list(stu_attr_aucs.values())):.4f} | Mean EmbCos={np.mean(oof_stu_cos):.4f}", flush=True)

    # 5. Export Dual-Output FP32 ONNX (logits + 64-dim embedding) & deploy to app/models/
    export_net = DistillStudentNet(pretrained=False).eval()
    export_net.load_state_dict(torch.load(best_state_path, map_location="cpu", weights_only=True))
    dummy = torch.randn(1, 3, 224, 224)
    onnx_path = MODELS_DIR / "engine2_pawpularity_v2.onnx"
    torch.onnx.export(
        export_net, dummy, str(onnx_path), opset_version=14, dynamo=False,
        input_names=["image"], output_names=["logits", "embedding"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
    )
    with torch.no_grad():
        pt_l, pt_e = export_net(dummy)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_l, ort_e = sess.run(None, {"image": dummy.numpy()})
    max_diff_l = float(np.max(np.abs(pt_l.numpy() - ort_l)))
    max_diff_e = float(np.max(np.abs(pt_e.numpy() - ort_e)))
    t_lat = time.perf_counter()
    for _ in range(20):
        sess.run(None, {"image": dummy.numpy()})
    avg_ms = (time.perf_counter() - t_lat) / 20.0 * 1000.0
    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
    print(f"ONNX v2 exported: {size_mb} MB | max_diff_logits={max_diff_l:.6f} | max_diff_emb={max_diff_e:.6f} | CPU={avg_ms:.1f} ms", flush=True)

    # Copy to app/models/engine2_pawpularity.onnx
    import shutil
    shutil.copy2(onnx_path, APP_DIR / "models" / "engine2_pawpularity.onnx")

    # 6. Precompute 64-dim embeddings for all pets in app/data/sample_pets.json (for Shelter-Twin matching!)
    sample_json = APP_DIR / "data" / "sample_pets.json"
    pets = json.loads(sample_json.read_text(encoding="utf-8"))
    mean_np = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std_np = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    for p in pets:
        img_p = APP_DIR / p["image"]
        with Image.open(img_p) as im:
            im = im.convert("RGB").resize((224, 224), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = ((arr - mean_np) / std_np)[None, ...]
        _, emb_out = sess.run(None, {"image": arr})
        p["embedding64"] = [round(float(v), 4) for v in emb_out[0]]
    sample_json.write_text(json.dumps(pets, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated {sample_json.name} with 64-dim Shelter-Twin embeddings for {len(pets)} pets!", flush=True)

    # 7. Save full v2 metrics JSON
    metrics = {
        "n_images": len(df),
        "cv_scheme": "StratifiedKFold(n_splits=5, 10-bin Pawpularity, random_state=42)",
        "teachers": {
            "swin_base_224_ridge": m_swin,
            "convnext_base_224_ridge": m_conv,
            "dual_teacher_ridge": m_dual_r,
            "dual_teacher_svr": m_dual_s,
            "dual_teacher_blend": m_teacher,
            "teacher_12attr_mean_roc_auc": round(float(np.mean(list(teacher_attr_aucs.values()))), 4),
            "teacher_12attr_roc_auc": teacher_attr_aucs,
        },
        "v1_student_baseline_rmse": 20.2346,
        "v2_distilled_student_oof": stu_metrics,
        "v2_student_fold_rmses": fold_stu_rmses,
        "v2_student_12attr_mean_roc_auc": round(float(np.mean(list(stu_attr_aucs.values()))), 4),
        "v2_student_12attr_roc_auc": stu_attr_aucs,
        "v2_student_mean_emb_cosine_vs_teacher": round(float(np.mean(oof_stu_cos)), 4),
        "onnx_v2_fp32": {
            "path": "engine2_pawpularity_v2.onnx",
            "size_mb": size_mb,
            "outputs": ["logits[1,13]", "embedding[1,64]"],
            "max_diff_logits": round(max_diff_l, 6),
            "max_diff_embedding": round(max_diff_e, 6),
            "cpu_latency_ms": round(avg_ms, 2),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (MODELS_DIR / "engine2_v2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"ALL DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
