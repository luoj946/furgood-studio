# FurGood Studio & RescueFund

**Zero-Server-GPU AI Digital Fundraising System for PetFinder.my**  
Built for the **Kaggle PetFinder.my — AI Fur Good** Research Hackathon.

- **Live Web App (GitHub Pages):** https://luoj946.github.io/furgood-studio/
- **Reproducible Kaggle Notebook:** https://www.kaggle.com/code/yetxisi/furgood-studio-rescuefund-zero-gpu-ai-fundraising
- **Demo Video V2 (2:44 HD, Neural Voice + Subtitles):** https://youtu.be/0YtlrKb3rn8
- **License:** Code under [MIT License](LICENSE); Documentation under CC BY 4.0

---

## Why FurGood Studio?
Analysis of all **14,993** PetFinder.my adoption profiles across **5,595** rescuers revealed a **2.38× rescuer equity gap**: individual rescuers (1–3 pets) face a **38.91%** long-stay (>100 days unadopted) rate versus **16.38%** at large shelters (>25 pets), while **48.2%** of pets are unvaccinated and **67.2%** are unsterilized.

FurGood Studio runs **all three AI engines 100% client-side in the browser** (verified FP32 ONNX Runtime Web WASM + compact JSON weights), reducing AI infrastructure operating cost to **$0.15/month (<$0.20) per 1,000 MAU** ($0.00 GPU server cost).

## Three Validated AI Engines
1. **Engine 1 — Long-Stay Risk & Fair Care-Fund Targeting (`models/train_engine1.py`)**:
   - Strict 5-Fold `GroupKFold(RescuerID)` across 14,993 profiles + 14,442 NLP sentiment JSONs.
   - Full blend: **0.7492 ROC-AUC** (raw) / **0.7440 ROC-AUC**, **0.0037 ECE**, **2.029× Top-20% lift** (OOF isotonic calibrated).
   - Live browser scorer (`app/models/engine1_client.json`, 1.9 KB): **0.7035 ROC-AUC**, **0.0087 ECE**, **1.817× lift**.
2. **Engine 2 — Dual-Teacher Distilled Pawpularity, 12-Attribute Diagnostics & Shelter Twin (`models/train_engine2_distill.py`)**:
   - Strict 5-Fold StratifiedKFold across 9,912 Pawpularity photos: offline Dual-Teacher (`Swin-Base-224` + `ConvNeXt-Base-224`) achieves **RMSE 17.5840** (`r=0.5224`, 12-Attr AUC `0.9056`).
   - Knowledge-distilled **Dual-Head Browser MobileNetV3-Large FP32 ONNX (`17.40 MB`, max diff `1e-6` vs. PyTorch, `44.0 ms` CPU latency)** achieves **5-Fold OOF RMSE 17.8131** (down **-2.4215** from v1 `20.2346`, `r=0.5023`), **0.9203 mean ROC-AUC** across all 12 photo attributes (`Collage 0.9932`, `Human 0.9788`, `Info 0.9787`, `Occlusion 0.9651`, `Near 0.9575`, `Eyes 0.8832`, `Blur 0.8782`), and outputs a **64-dim L2-normalized vector** (`0.8649` cosine alignment with the dual teacher) powering 100% client-side **Shelter Twin** visual matching.
3. **Engine 3 — Anti-Abuse Sponsored Micro-Donation Shield (`models/train_engine3_antifraud.py`)**:
   - Days 1–14 train / Days 15–21 temporal test (`N = 20,000` with Office/Campus NAT humans & stealth click farms).
   - Cuts legitimate Office/Campus NAT false positives from **91.36%** (Rule-Only) down to **0.96%** (**0.9981 ROC-AUC**, **90.33%** sponsor pool protected).

## Repository Structure
- `app/` — Pure-static web app (`index.html`, `widget.js`, `models/`, `data/sample_pets.json`, `assets/`) deployed to GitHub Pages
- `models/` — Training scripts and verified benchmark metrics (`engine1_metrics.json`, `engine2_metrics.json`, `engine3_metrics.json`)
- `notebooks/furgood_engine_kaggle.ipynb` — End-to-end reproducible Kaggle Notebook
- `docs/writeup_draft.md` & `docs/demo_video_script.md` — Competition writeup (≤1,500 words) and ≤3-minute demo script

## Compliance & Sandbox Notice
- **Zero live scraping:** Uses strictly the official Kaggle PetFinder.my starter datasets.
- **On-device privacy:** Uploaded photos are processed locally in WebAssembly and never leave the browser.
- **Simulated sandbox:** All Malaysian FPX / DuitNow QR / Card pledges and sponsor-matching hooks in the live demo are clearly labeled sandbox simulations (no real charges).
