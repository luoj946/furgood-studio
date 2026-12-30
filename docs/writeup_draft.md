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

### Engine 2 — Multi-Task Pawpularity & 12-Attribute Photo Diagnostics
Empirical EDA on all **9,912** Pawpularity images (`mean 38.04`, `std 20.59`) revealed that the 12 binary metadata flags have negligible linear signal (`max |r| = 0.0235`). We verify this via 5-Fold StratifiedKFold baselines (`Mean RMSE = 20.5912`, `Ridge = 20.5929`, `HGB = 20.6277`), then train a multi-task **MobileNetV3-Large-100** jointly predicting continuous Pawpularity and all 12 composition attributes:

- **5-Fold OOF Vision Performance (N=9,912):** **RMSE `20.2346`** (`MAE 15.2840`, `Pearson r = 0.3252`, `Spearman rho = 0.2701`) vs. `20.5912` Mean baseline (`-0.3566` RMSE improvement across all 5 folds: `20.0276`, `20.5653`, `20.3077`, `20.2091`, `20.0585`).
- **12-Attribute Photo Diagnostics:** **`0.7930` mean ROC-AUC** across all 12 attributes, led by `Collage` (`0.9647`), `Human` (`0.9365`), `Occlusion` (`0.9064`), `Near` (`0.8959`), `Info` (`0.8600`), `Group` (`0.8085`), `Face` (`0.7983`), and `Eyes` (`0.7728`).
- **Honest Error Analysis & Quantization Audit:** Regression-to-the-mean dominates extreme Pawpularity tails (`High >50`: mean true `71.04` vs. pred `44.97`, `RMSE 31.93`; `Mid 25–50`: `RMSE 12.26`), while `Action` (`n` sparse) sits at `0.4986` AUC—so our coaching UI intentionally surfaces only high-confidence diagnostics (`Blur`, `Occlusion`, `Eyes`, `Near`, `Collage`, `Info`). Furthermore, during ONNX export we audited dynamic `QUInt8` quantization (`4.42 MB`), detected severe numerical drift (`max_logit_diff = 1056.8` on MobileNetV3 Conv/HardSwish layers), and **rejected the drifted Q8 artifact** in favor of verified **FP32 ONNX (`16.86 MB`, max diff `0.000359` vs. PyTorch, `49.3 ms` CPU latency)** cached once in the browser via ONNX Runtime Web WASM.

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
- **4 Interactive Workflows:** (1) RescueFund High-Need Pet Feed & Custom Pet Scorer (Engine 1), (2) PawCard Studio with live ONNX WASM photo scoring, 12-attribute coaching tips, and downloadable HTML5 Canvas PawCard (Engine 2), (3) Interactive Anti-Fraud Simulator comparing Rule-Only vs. ML on NAT humans and bots (Engine 3), and (4) Transparent Unit Economics & Simulated Malaysian **FPX / DuitNow QR** micro-donation flow.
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
| **Total Operating Cost / 1,000 MAU** | **$0.15/mo (<$0.20)** | **Zero GPU servers; 16.86 MB ONNX cached locally ($0 CDN bandwidth)** |
| Direct Micro-Donations (2.5% conv × RM 30) | **RM 750 (~$168)** | Local FPX / DuitNow QR (~0–1% fee vs. 3.9% cards) |
| Sponsor-Matched Actions (600 verified × RM 0.50) | **RM 300 (~$67)** | Protected by Engine 3 anti-abuse filter |
| **Projected Net Funds Raised / 1,000 MAU** | **~RM 1,040 (~$233)** | **Gross RM 1,050 (~$235) after ~1% FPX fees · >1,500× AI-infra ROI** |

*Note: Revenue figures are transparent scenario projections based on conservative charity conversion benchmarks, clearly separated from our measured model validation and hosting cost metrics.*
