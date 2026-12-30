# FurGood Studio & RescueFund

**Zero-Server-GPU AI Digital Fundraising System for PetFinder.my**  
Built for the **Kaggle PetFinder.my — AI Fur Good** Research Hackathon.

- **Live Web App (GitHub Pages):** https://luoj946.github.io/furgood-studio/
- **Reproducible Kaggle Notebook:** https://www.kaggle.com/code/yetxisi/furgood-studio-rescuefund-zero-gpu-ai-fundraising
- **Demo Video (2:25 HD):** https://youtu.be/HKJYp9zQOVQ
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
2. **Engine 2 — Multi-Task Pawpularity & 12-Attribute Photo Diagnostics (`models/train_engine2_fast.py`)**:
   - 5-Fold StratifiedKFold across 9,912 Pawpularity photos: **RMSE 20.2346** (`r=0.3252`) vs. Mean baseline `20.5912`, and **0.7930 mean ROC-AUC** across all 12 photo attributes (`Collage 0.9647`, `Human 0.9365`, `Occlusion 0.9064`, `Near 0.8959`, `Eyes 0.7728`).
   - Verified **FP32 ONNX (`16.86 MB`, max diff `0.000359` vs. PyTorch, `64.3 ms` browser WASM latency)** after auditing and rejecting dynamic `QUInt8` drift.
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
