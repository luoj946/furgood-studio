# FurGood Studio & RescueFund: Zero-Server-GPU AI Fundraising for PetFinder.my

## 1. Problem & Strategic Thesis
Digital fundraising for animal welfare faces two compounding structural bottlenecks:

1. **Severe Rescuer Equity Gap:** Analysis of all **14,993** PetFinder.my adoption profiles across **5,595** unique rescuers shows that **27.99%** (4,197) of pets remain unadopted after 100 days (`AdoptionSpeed == 4`). Critically, pets listed by **individual rescuers (1–3 pets, n=6,353)** suffer a **38.91%** long-stay rate versus **16.38%** at **large shelters (>25 pets, n=3,829)** — a **2.38× disparity**. Meanwhile, **48.2%** of listed pets are unvaccinated and **67.2%** are unsterilized. Traditional fundraising funnels donations to high-visibility shelters while long-stay individual-rescuer pets lack both photo polish and medical funding.
2. **Prohibitive AI Infrastructure Costs:** Cloud GPU inference and commercial LLM APIs consume NGO fundraising margins and break down under viral traffic spikes.

**Our Solution — FurGood Studio & RescueFund** is a live, zero-server-GPU digital fundraising system built specifically for PetFinder.my's Malaysian rescue ecosystem. Every AI model runs **100% client-side in the user's browser** (verified FP32 ONNX Runtime Web WASM + compact JSON weights), driving operating costs to **$0.15/mo (<$0.20) per 1,000 Monthly Active Users (MAU)** while combining three tightly integrated revenue loops:
- **RescueFund Targeting (Engine 1):** Directs micro-donations to high-need, long-stay pets with transparent Malaysian Ringgit (`RM`) medical milestones.
- **PawCard Studio & Photo Coach (Engine 2):** Scores any uploaded pet photo in-browser, diagnoses 12 composition attributes (`Eyes`, `Face`, `Blur`, `Occlusion`, etc.), generates shareable branded PawCards, and converts viral pet-lover traffic into micro-donations and sponsor matches.
- **Anti-Abuse Sponsor Pool (Engine 3):** Protects sponsor-matched micro-donations (`RM 0.50` per verified share/coaching action) from click farms without falsely blocking legitimate Malaysian office/campus NAT networks.

---

## 2. Data Science & Modeling (Leakage-Free Validation & Honest Baselines)

### Engine 1 — Long-Stay Risk & Fair Care-Fund Targeting
To prevent shelter-ID memorization, all models are evaluated using strict **5-Fold `GroupKFold` grouped by `RescuerID`** on all 14,993 profiles + 14,442 Google NLP sentiment JSONs.

| Model (5-Fold Rescuer-Grouped OOF) | ROC-AUC | PR-AUC | Brier | ECE | Top-20% Precision | Top-20% Lift |
|---|---:|---:|---:|---:|---:|---:|
| Dummy Prior | 0.4623 | 0.2638 | 0.2020 | 0.0000 | 25.21% | 0.901× |
| TF-IDF Text Only | 0.6305 | 0.3721 | 0.1941 | 0.0162 | 39.65% | 1.416× |
| Logistic Tabular | 0.7286 | 0.5091 | 0.1744 | 0.0109 | 54.85% | 1.959× |
| HGB Tabular + Sentiment | 0.7444 | 0.5288 | 0.1705 | 0.0130 | 56.62% | 2.023× |
| **Engine 1 Blend (0.82 HGB + 0.18 TF-IDF)** | **0.7492** | **0.5350** | **0.1693** | 0.0149 | **57.12%** | **2.040×** |
| **Engine 1 Calibrated (OOF Isotonic)** | **0.7440** | **0.5233** | **0.1699** | **0.0037** | **56.79%** | **2.029×** |
| Client-Side Zero-Cost Scorer (23-feat JSON) | 0.7035 | 0.4675 | 0.1807 | 0.0087 | 50.85% | 1.817× |

- **Feature Attribution & Actionability:** Permutation importance confirms `Age` (+0.1297), `Breed1` (+0.0535), `Quantity` (+0.0229), `PhotoAmt` (+0.0209), `desc_words` (+0.0114), `Fee` (+0.0107), and `Sterilized` (+0.0097) drive long-stay risk. Notably, `PhotoAmt` and `desc_words` are directly improvable by rescuers inside FurGood Studio.
- **Subgroup Fairness Audit:** Across Dogs (`AUC 0.7465`, `ECE 0.0098`) and Cats (`AUC 0.7391`, `ECE 0.0084`), calibration stays tight. Because individual rescuers exhibit `38.91%` base risk vs. `16.38%` for large shelters, our Fair Care-Fund allocator weights calibrated risk alongside concrete medical needs (unvaccinated/unsterilized/injured), producing a median target of **RM 315** (mean **RM 328.53**; top-20% high-risk mean **RM 410.60**).
- **Honest Limitation:** In the extreme tail (`p > 0.90`, `n=22`), observed long-stay rate is `68.18%` due to small-sample isotonic variance; we cap risk multipliers at `p = 0.85` to prevent over-allocation.

### Engine 2 — Dual-Teacher Distilled Pawpularity, 12-Attr Diagnostics & Shelter Twin
Empirical EDA on all **9,912** Pawpularity images (`mean 38.04`, `std 20.59`) shows the 12 metadata flags carry negligible linear signal (`max |r| = 0.0235`, 5-Fold StratifiedKFold baselines: `Mean RMSE = 20.5912`, `Ridge = 20.5929`, `HGB = 20.6277`). To deliver frontier vision accuracy at **$0.00 server cost**, we build a **Dual-Teacher Knowledge Distillation** pipeline:

- **Offline Dual-Teacher (`Swin-Base-224` + `ConvNeXt-Base-224`):** 5-Fold OOF **RMSE `17.5840`** (`MAE 12.6677`, `Pearson r = 0.5224`, `Spearman rho = 0.4820`; `0.9056` 12-Attr AUC), outperforming single teachers (`Swin 18.0206`, `ConvNeXt 17.8950`).
- **Distilled Dual-Head Browser Student (`MobileNetV3-Large`, 5-Fold OOF):** Jointly distilling teacher Pawpularity, 12 attributes, and 64-D PCA semantic embeddings drops browser **RMSE from `20.2346` (v1) to `17.8131`** (`-2.4215`, folds: `17.48`, `18.17`, `18.01`, `17.83`, `17.56`; `r = 0.5023`), lifts **12-Attr Mean ROC-AUC from `0.7930` to `0.9203`** (`Collage 0.9932`, `Human 0.9788`, `Info 0.9787`, `Occlusion 0.9651`, `Near 0.9575`, `Eyes 0.8832`, `Blur 0.8782`, `Action 0.7140`), and achieves **`0.8649` cosine alignment** with the 2048-D dual teacher to power instant client-side **Shelter Twin** visual matching.
- **Honest Quantization Audit:** Dynamic `QUInt8` caused severe drift (`max_logit_diff = 1056.8`) on MobileNetV3 Conv/HardSwish layers and was **rejected**; we ship verified **FP32 ONNX (`17.40 MB`, max diff `1e-6` logits / `0.0` embedding vs. PyTorch, `44.0 ms` CPU)** cached locally in WebAssembly.

### Engine 3 — Anti-Abuse Sponsored Micro-Donation Verification
Sponsor-matched micro-donations (`RM 0.50` per verified action) are vulnerable to click farms, while naive IP rate-limiting breaks Malaysian office and university NAT networks. On a documented 20,000-session temporal benchmark (Days 1–14 train, Days 15–21 test) with overlapping **Office/Campus NAT humans** and **Stealth Residential Click Farms**:

| Model (Days 15–21 Temporal Test) | ROC-AUC | PR-AUC | Overall Human FPR | Office/Campus NAT FPR | Sponsor Pool Protected |
|---|---:|---:|---:|---:|---:|
| Rule-Only IP/Velocity Baseline | 0.9590 | 0.7301 | 13.52% | **91.36%** | 98.58% |
| Isolation Forest (Unsupervised) | 0.8833 | 0.6210 | 36.46% | 70.23% | 90.38% |
| Logistic Edge Scorer (Browser JSON) | 0.9908 | 0.9538 | 2.70% | 18.73% | 91.36% |
| **HGB Full Anti-Fraud** | **0.9981** | **0.9885** | **0.14%** | **0.96%** | **90.33%** |

By replacing naive IP caps with behavioral telemetry (interaction cadence, pointer entropy, viewport/canvas signals), Engine 3 cuts legitimate Office/Campus NAT false positives from **91.36% down to 0.96%** while preventing **>90%** of sponsor-pool leakage.

---

## 3. Product Architecture, UX & Compliance
- **Live Web App (`app/index.html`) + Embeddable Widget (`app/widget.js`):** One `<script>` tag embeds the RescueFund micro-donation card directly onto any PetFinder.my pet listing page with zero backend changes.
- **4 Interactive Workflows (EN / BM / 中文 Trilingual):** (1) RescueFund High-Need Pet Feed & Custom Pet Scorer (Engine 1), (2) PawCard Studio with live distilled ONNX WASM photo scoring, 64-D **Shelter Twin** lookalike matching, 12-attribute coaching, and 3 downloadable HTML5 Canvas PawCard themes (Engine 2), (3) Interactive Anti-Fraud Simulator comparing Rule-Only vs. ML on NAT humans and bots (Engine 3), and (4) Transparent Unit Economics & Simulated Malaysian **FPX / DuitNow QR** micro-donation flow.
- **Live Links & Reproducibility:**
  - Live Web App (GitHub Pages): `https://luoj946.github.io/furgood-studio/`
  - Public Open-Source Repository (MIT): `https://github.com/luoj946/furgood-studio`
  - Reproducible Kaggle Notebook: `https://www.kaggle.com/code/yetxisi/furgood-studio-rescuefund-zero-gpu-ai-fundraising`
  - Demo Video (≤3:00): `https://youtu.be/HKJYp9zQOVQ`
- **Payout Flow & Sandbox Boundaries:** In production, donors pay via Malaysian **FPX / DuitNow QR** (~0–1% local rail fee) into a PetFinder.my escrow ledger, which disburses verified medical milestones (vaccination, sterilization, vet bills) directly to registered shelters or individual rescuers upon clinic receipt upload, while corporate pet-food sponsors fund the matched pool (`RM 0.50` per Engine 3-verified action). In this live hackathon demo, all payment checkouts and sponsor matching hooks are **explicitly simulated in a sandbox** (no real charges), all uploaded photos stay 100% on-device, zero live PetFinder.my scraping is performed, and code/docs are licensed under **MIT** / **CC BY 4.0**.

---

## 4. Operating Cost & Margin Efficiency (Per 1,000 MAU)

| Component | Monthly Cost / Revenue (1,000 MAU) | Basis |
|---|---:|---|
| Static Hosting & CDN (Cloudflare / GitHub Pages) | **$0.00** | Free tier + Browser Cache API for ONNX weights |
| Client-Side AI Inference (Engines 1, 2, 3) | **$0.00** | 100% browser WASM + JSON weights |
| Optional Verification Edge Worker | **$0.00 – $0.15** | Cloudflare Workers free tier (100k req/day) |
| **Total Operating Cost / 1,000 MAU** | **$0.15/mo (<$0.20)** | **Zero GPU servers; 17.40 MB ONNX cached locally ($0 CDN bandwidth)** |
| Direct Micro-Donations (2.5% conv × RM 30) | **RM 750 (~$168)** | Local FPX / DuitNow QR (~0–1% fee vs. 3.9% cards) |
| Sponsor-Matched Actions (600 verified × RM 0.50) | **RM 300 (~$67)** | Protected by Engine 3 anti-abuse filter |
| **Projected Net Funds Raised / 1,000 MAU** | **~RM 1,040 (~$233)** | **Gross RM 1,050 (~$235) after ~1% FPX fees · >1,500× AI-infra ROI** |

*Note: Revenue figures are transparent scenario projections based on conservative charity conversion benchmarks, clearly separated from our measured model validation and hosting cost metrics.*
