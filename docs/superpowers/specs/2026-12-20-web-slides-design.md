# Design Spec: Offline Interactive Web Slide Deck for Secure Federated Learning Defense

- **Date:** 2026-12-20
- **Course:** NT219 / NT2205 (Cryptography and Applications, UIT, VNU-HCM)
- **Topic:** Topic 23, Narrow Topic 1: Secure Federated Learning Architecture using SecAgg+, Multi-Layer Poisoning Robustness, and Post-Quantum ML-DSA Provenance
- **Branch Scope:** `feature/tv3-infra-pqc` (Git branch for slide files; zero modifications to `src/common/config.py` or TV1/TV2 source files)
- **Content Scope (Whole Team):** The presentation represents the **entire 3-member capstone team (TV1, TV2, TV3)** equally across all 3 architectural pillars (TV1 SecAgg+ & Flower Strategy, TV2 MedMNIST/ToyCNN & DLG/Backdoor Attacks, TV3 Multi-Layer Robustness & PQC/Infra), written in a unified team voice ("nhóm").

---

## 1. Intent, Audience, and Constraints

### 1.1 Presentation Context
- **Format:** 1 main presenter speaking live, supported by 2 teammates handling committee Q&A.
- **Target Duration:** 6 minutes 40 seconds for the main deck (comfortably under the 10-minute hard cap, leaving buffer time).
- **Mandatory Narrative Pillars:**
  1. The concrete healthcare problem, 3-dimensional threat model, and the Cryptographic Paradox.
  2. The 3-pillar architecture and its F0 to F14 protocol lifecycle.
  3. Engineering rationale for every major architectural choice (why SecAgg+ over HE/CKKS, why M521 over M31 for 256-bit seeds, why multi-layer F5 + F10 + F12 over Krum/Trimmed Mean, why pure-Python ML-DSA-65 + Monotonic Counter).
  4. Real measured experimental evidence from `evidence/` proving the choices work on 100% laptop CPU.

### 1.2 Hard Technical Constraints
- **100% Offline Execution:** Opens directly in any modern Chromium/Firefox/Edge browser via `file://` or a static local server with zero CDN requests, zero external fonts, zero Node.js runtime, and zero Python backend required during presentation.
- **Evidence-Only Numbers (Anti-Slop R-17, R-36, C-5):** Every quantitative figure comes directly from verified files in `evidence/` and `src/common/config.py`. No target projections are presented as measured results without explicit labeling; real measured data (`data_source: "real"`) is used throughout.
- **Portable Backup Option:** Build script supports an optional `--portable` flag that packages the deck into a single self-contained HTML file (`slides/dist/sfl_defense_deck.html`) with inlined CSS, JS, data, and Base64 real PNG for USB/projector backup.

---

## 2. Anti-Slop Design Direction and Purpose Decisions

### 2.1 Design Read and Liveliness Dials
> Reading this as: Academic defense web slide deck for a UIT cryptography committee and technical instructors, in an Editorial Clinical-Paper style, dial **ENERGY 2 / RHYTHM 3 / MOTION 2**.

- **ENERGY 2 (Balanced):** Authoritative academic-clinical clarity suitable for a defense projector; neither sterile white-and-grey nor decorative agency hype.
- **RHYTHM 3 (Asymmetric, mixed compositions):** Each of the 9 main slides uses a layout composition shaped by its specific argument (no repeated 3-card templates, no bento-grid mosaics, no nested boxes).
- **MOTION 2 (Purposeful transitions):** Transitions occur only on presenter interaction (slide navigation, F0 to F14 step highlighting, F5/F10/F12 funnel scenario switch, S1 to S4 chart toggle). Zero looping pulses, zero floating animations, full `@media (prefers-reduced-motion: reduce)` compliance.

### 2.2 Identity Motif
**Clinical Folio:** Warm archival paper canvas (`#F7F6F2`) to cut classroom projector glare, crisp hairline editorial rules separating analytical regions, sharp-cornered protocol flow indices (`F0` to `F14`, `border-radius: 4px`), and tabular monospace numerals (`font-variant-numeric: tabular-nums`) anchored directly to the scientific question each visual answers.

### 2.3 Verified Palette (WCAG AA Checked via `antislop-human/contrast-check.py`)
Active palette is capped at **2 core colors + 1 deliberate accent** plus neutrals (R-29):

| Token | Hex | Role & Purpose | Verified Contrast |
| :--- | :--- | :--- | :--- |
| `--bg-paper` | `#F7F6F2` | Warm paper slide canvas (anti-glare on projectors) | Base |
| `--bg-sheet` | `#FFFFFF` | Data chart and real image sheet | Base |
| `--ink` | `#111827` | Primary headings and body prose | `16.40:1` on `#F7F6F2` (PASS) |
| `--ink-muted` | `#4B5563` | Captions, axis labels, citations | `6.99:1` on `#F7F6F2`, `7.56:1` on `#FFFFFF` (PASS) |
| `--border-ui` | `#57534E` | Interactive control borders & secondary rules | `7.05:1` on `#F7F6F2` (PASS >= 3:1 & 4.5:1) |
| `--teal` (Core 1) | `#0D665F` | Architecture, SecAgg+, verified defense states | `6.30:1` on `#F7F6F2`, `6.81:1` with `#FFFFFF` (PASS) |
| `--teal-tint` | `#E6F4F1` | Subtle active selection fill paired with `--teal` text | `6.03:1` (`#0D665F` on `#E6F4F1`, PASS) |
| `--crimson` (Core 2) | `#B91C1C` | Real attack data only (DLG leak, ASR 100%, Tamper) | `5.98:1` on `#F7F6F2`, `6.47:1` with `#FFFFFF` (PASS) |
| `--crimson-tint` | `#FEE2E2` | Attack callout surface paired with `--crimson` text | `5.30:1` (`#B91C1C` on `#FEE2E2`, PASS) |
| `--ochre` (Accent) | `#92400E` | Paradox highlight, Dropout event, honest limitation note | `6.56:1` on `#F7F6F2`, `6.37:1` on `#FEF3C7` (PASS) |
| `--ochre-tint` | `#FEF3C7` | Warning callout surface paired with `--ochre` text | `6.37:1` (PASS) |

### 2.4 Typography (Offline-Safe, Full Vietnamese Diacritics)
- **Headings (`--font-serif`):** `"Georgia", "Cambria", "Times New Roman", serif`. Chosen for academic monograph character, breaking away from default sans-serif AI slide templates.
- **Body & Tables (`--font-sans`):** `"Segoe UI", system-ui, -apple-system, sans-serif`. High projector legibility and crisp Vietnamese diacritic rendering across Windows/macOS/Linux.
- **Protocol IDs & Metrics (`--font-mono`):** `"Cascadia Mono", "Consolas", ui-monospace, monospace` with `font-variant-numeric: tabular-nums`. Used strictly for flow tags (`F5`, `F10`, `F12`), byte sizes, hashes, and math formulas, never as decorative large headings.

### 2.5 Explicit Anti-Slop Purpose Guardrails
- **R-02 (Copywriting):** Zero em dashes (`—`) anywhere in slide copy, UI chrome, speaker notes, or captions. Use commas, colons, periods, or parentheses.
- **R-04 / R-09:** Zero decorative emoji in UI or slides. No eyebrow pill above H1. Status labels appear only when marking a real protocol state (e.g., `ADMIT`, `REJECT F10`, `REJECT F12`, `BLOCKED 9/9`) and always include text alongside color.
- **R-10 / R-12 / R-13:** Zero glassmorphism, zero glow effects, shadows limited to elevated modal overlays (`overview`, `lightbox`, `notes drawer`).
- **R-23 (Visual Assets):** Uses real experimental image `evidence/d6_privacy_attacks/dlg_medmnist/tv2_dlg_study_grid.png` and data-driven SVGs generated from real `evidence/` JSON files. No fabricated logos, avatars, or decorative stock illustrations.

---

## 3. Slide Deck Structure and Pacing (9 Main Slides + 3 Q&A Appendix Slides)

### 3.1 Main Presentation Flow (Target: 6m 40s)

| Slide | Title & Core Argument | Layout Composition (RHYTHM 3) | Interactive Element | Time |
| :---: | :--- | :--- | :--- | :---: |
| **01** | **Bảo mật Federated Learning Y tế: SecAgg+, Phòng vệ Đa tầng & PQC ML-DSA-65** | Asymmetric 65/35 editorial cover. Left: serif title, UIT NT219/NT2205 metadata, 3-hospital PneumoniaMNIST context. Right: structured contract specification sheet (44,400 params / 173.44 KB, 4,708 train + 524 val + 624 test, Non-IID alpha 0.5, 100% CPU). | Start deck CTA button (`Bắt đầu trình bày`) jumping to Slide 02. | 0:30 |
| **02** | **Vấn đề thực tiễn & Nghịch lý Mật mã (Cryptographic Paradox)** | Left column: 3 ranked threat rows separated by thin rules (Server DLG/InvertingGradients SSIM 0.9429, Malicious Client TW Hue Backdoor gamma 10 -> ASR 100% or Dropout, Network/Quantum Tamper & Rollback). Right column: custom SVG loop diagram illustrating the Cryptographic Paradox (masking hides gradients from DLG, blinding server defenses against Backdoor). | Toggle highlight on the 3 threats to illuminate each broken link in the Paradox diagram. | 0:50 |
| **03** | **Kiến trúc 3 Trụ cột trên vòng đời 15 luồng (F0 đến F14)** | Full-width interactive SVG architecture diagram (3 Hospital Nodes on left -> PQC Control Plane & SecAgg+ Channel -> Orchestrator, Norm Check & Held-out Gate on right). Compact caption bar beneath. | 3 Pillar filter buttons (`Tất cả`, `Trụ cột 1: SecAgg+`, `Trụ cột 2: Phòng vệ F5/F10/F12`, `Trụ cột 3: PQC FIPS 204`) + Step walkthrough button (`Bước tiếp`) highlighting sequential flow groups (F0-F3, F4-F7, F8-F10, F11-F14). | 0:55 |
| **04** | **Lý do chọn Trụ cột 1: SecAgg+ thay vì Homomorphic Encryption (HE)** | Direct 2-column engineering comparison (`HE / CKKS: Loại bỏ` vs `SecAgg+: Lựa chọn`) anchored by proportional SVG scale bars (Payload: measured 173.44 KB vs ~5,000 KB CKKS literature/proposal baseline from `README.md` Section 2.1; Unmask latency: measured 0.82 to 1.28 ms in `corpus_d3_secagg.json` vs 15 to 20 s HE CPU baseline, with source badges clearly distinguishing measured vs reference baseline). Footer callout explaining the `M31 -> M521` prime field upgrade preserving full 256-bit seed entropy and Shamir `(t=2, n=3)` dropout recovery. | Toggle between `Băng thông & Độ trễ` and `Cơ chế chịu lỗi Dropout (D3)` views inside the comparison panel. | 0:55 |
| **05** | **Lý do chọn Trụ cột 2: Phòng vệ đa tầng F5 + F10 + F12** | Top lead note explaining why server-side Trimmed Mean/Krum (`compatible_with_secagg: false`, ASR 5.13% on Plain FL) cannot run inside SecAgg+. Main visual: horizontal 3-gate defense funnel (`F5 Local L2 Clip <= 1.50` -> `F10 Aggregate Norm <= 4.50` -> `F12 Held-out Gate ASR <= 5%`, 524 isolated val images). | 2 real-logic simulation buttons: `Kịch bản A: Kẻ tấn công bỏ qua F5 (scale gamma=10)` (caught at F10, norm > 4.50) vs `Kịch bản B: Kẻ tấn công né F5/F10 bằng cập nhật chuẩn nhỏ` (caught at F12 when val ASR > 5%). | 0:55 |
| **06** | **Lý do chọn Trụ cột 3: PQC ML-DSA-65 thuần Python & Anti-Rollback** | Left: proportional payload overhead SVG bar (3,309 B signature = 1.86% of 177,600 B model vector) + CPU latency bars from Corpus D8 (Keygen 14.45 ms, Sign 72.57 ms, Verify 12.71 ms). Right: F2 (`RoundManifest`) & F13 (`ModelRelease`) domain separation + Monotonic Counter (NIST SP 800-193) workflow explaining pure-Python `dilithium-py` choice (zero C++ build toolchain). | Interactive step selector showing what breaks in F2/F13 when an attacker tampers with `C`, flips 1 signature bit, replays version 2 after restart, or reuses a manifest signature as a release signature. | 0:45 |
| **07** | **Bằng chứng thực đo 1: Bảo vệ Riêng tư (D6) & Control Plane (D8)** | 60/40 split. Left: real PNG `tv2_dlg_study_grid.png` with explicit numeric callouts (`Plain Init InvertingGradients: SSIM 0.9429, PSNR 30.36 dB, Label 100%` -> `SecAgg+ Masked Upload: SSIM 0.0275, PSNR 9.37 dB, Label 50%`). Right: compact audit table summarizing `9/9` Tamper & Rollback attacks blocked (`T1-T5` Manifest, `R1-R4` Release). | `Phóng to ảnh X-quang` button opening keyboard-accessible Lightbox (`Esc` to close) so committee members in the back row can inspect reconstructions clearly. | 0:40 |
| **08** | **Bằng chứng thực đo 2: 4 Kịch bản Vàng (Ablation Study)** | Top compact summary strip of final Round-10 real metrics (`S1: 83.33%`, `S2: 83.33%`, `S3: 68.11% / ASR 100%`, `S4: 84.29% / ASR 1.79%`). Main focal visual: custom SVG dual-metric line chart (Clean Accuracy and Backdoor ASR across Rounds 1 to 10 from `ablation_results.json`) with explicit callout markers on S4 rounds rejected by `F12` (rounds 2, 5, 8) and `F10` (round 10). | Scenario selector tabs (`Cả 4 kịch bản`, `S1 Plain`, `S2 SecAgg+ Dropout`, `S3 Backdoor không phòng vệ`, `S4 Toàn kiến trúc`) dynamically updating the SVG curves and decision annotation. | 0:45 |
| **09** | **Kết luận & Sẵn sàng Phản biện / Demo** | Clean 2-column problem-to-evidence closing matrix mapping the 4 threats from Slide 02 directly to verified metrics (Privacy SSIM 0.0275, Dropout 0.82 ms / 83.33% Acc, Backdoor ASR 1.79% / 84.29% Acc, PQC 9/9 Blocked). Bottom strip: 4-container CPU Docker Compose readiness note + quick jump buttons to Q&A Appendix (A1, A2, A3). | Direct buttons to jump to Appendix `A1`, `A2`, `A3` for supporter Q&A. | 0:25 |

### 3.2 Hidden Q&A Appendix Slides (for 2 Supporters, accessible via `A` key or Appendix bar)
- **A1 (Toán học SecAgg+ & 4 trạng thái Corpus D3):** Full Double-Masking formula ($y_i = \Delta_i + \text{PRG}(b_i) + \sum_{j>i}\text{PRG}(s_{ij}) - \sum_{j<i}\text{PRG}(s_{ji})$), Shamir Lagrange over $M_{521}$, and real 4-case D3 table (`all_three_clients`: 1.28 ms, err $1.49\times 10^{-8}$; `drop_after_upload`: 0.82 ms, err $1.49\times 10^{-8}$; `drop_before_upload`: fail-closed; `live_below_threshold`: fail-closed).
- **A2 (Giới hạn trung thực & So sánh Baseline):** Honest scientific discussion of `D_secagg_aggregate_of_3_InvertingGradients` (SSIM 0.4149, PSNR 16.05 dB, label 50% when attacking the unmasked sum of only 3 hospitals -> mitigated in production by larger cohorts or light DP), plus Trimmed Mean Plain FL comparison (`tv2_trimmed_mean_baseline.json`: ASR 5.13%, incompatible with SecAgg+) and CPU latency breakdown.
- **A3 (Chi tiết 9/9 Test PQC & Đối soát chéo TV1 / TV2 / TV3):** Complete 9-row table (`T1` to `T5`, `R1` to `R4`) with exact attack descriptions and blocked reasons from `tv2_tamper_rollback_attacks.json`, plus 3-member code ownership and cross-verification summary.

---

## 4. Technical Architecture, Data Pipeline, UI States, and Testing

### 4.1 File & Module Structure
```text
scripts/
└── build_slides_data.py        # Reads evidence/ + config.py -> builds slides/data/evidence_data.js (+ optional --portable single HTML)
slides/
├── index.html                  # Semantic HTML5 shell (landmarks, slides, overview modal, notes drawer, lightbox)
├── styles.css                  # Clinical Folio tokens, 9 distinct slide layouts, responsive reflow, focus-visible, print PDF CSS
├── assets/
│   └── tv2_dlg_study_grid.png  # Copied verbatim from evidence/d6_privacy_attacks/dlg_medmnist/tv2_dlg_study_grid.png
├── data/
│   └── evidence_data.js        # Auto-generated JS bundle (`window.SFL_SLIDES_DATA = {...}`), works over file:// with zero CORS
└── js/
    ├── charts.js               # Pure SVG data charts (HE vs SecAgg+ bars, PQC bars, S1-S4 10-round line chart)
    ├── diagrams.js             # Interactive SVGs (Paradox loop, F0-F14 architecture walkthrough, F5-F10-F12 funnel simulator)
    └── deck.js                 # Navigation, hash routing, overview grid, appendix jump, presenter notes + 6:40 timer, lightbox, UI states
tests/
└── test_slides_bundle.py       # Automated verification of data fidelity, build pipeline, and Anti-Slop copy checks
```

Each module has a single responsibility and clean boundary:
- `scripts/build_slides_data.py` is the only bridge reading `evidence/` and `src/common/config.py`. It validates required keys and `data_source == "real"` flags before emitting `slides/data/evidence_data.js`.
- `slides/js/charts.js` and `slides/js/diagrams.js` are pure rendering modules that take data objects and mount into provided DOM containers, exposing explicit update methods when interactive controls change state.
- `slides/js/deck.js` owns presentation state (`currentSlideId`, `overviewOpen`, `notesOpen`, `lightboxOpen`, `timerState`), keyboard bindings, ARIA updates, and focus management.

### 4.2 Data Flow & Offline Reliability
1. Run `python scripts/build_slides_data.py` whenever `evidence/` updates.
2. Script parses:
   - `src/common/config.py` (constants: `TOTAL_MODEL_PARAMS`, `PARAM_VECTOR_BYTES`, `SEED_FIELD_PRIME`, `L2_NORM_CLIPPING_BOUND`, `SERVER_AGGREGATE_NORM_MAX`, `MAX_ALLOWED_ASR`, `HOSPITAL_CLIENTS`, ML-DSA-65 byte sizes)
   - `evidence/ablation/ablation_results.json`
   - `evidence/d3_secagg/corpus_d3_secagg.json`
   - `evidence/d6_privacy_attacks/tv2_dlg_study.json`
   - `evidence/d7_robustness_poisoning/tv3_gate_admit.json` & `tv3_gate_reject.json`
   - `evidence/ablation/tv2_trimmed_mean_baseline.json`
   - `evidence/d8_pqc_provenance/corpus_d8_pqc_provenance.json` & `tv2_tamper_rollback_attacks.json`
3. Writes `slides/data/evidence_data.js` (`window.SFL_SLIDES_DATA`) and copies `tv2_dlg_study_grid.png` to `slides/assets/`.
4. `slides/index.html` loads `data/evidence_data.js`, `js/charts.js`, `js/diagrams.js`, and `js/deck.js` via standard `<script defer>` tags so opening `slides/index.html` directly from Windows Explorer (`file:///...`) works offline without a web server.
5. Optional `python scripts/build_slides_data.py --portable` writes `slides/dist/sfl_defense_deck.html` by embedding CSS, JS, JSON data, and Base64 PNG cleanly into a single distributable file (never patching source files in place, obeying R-33).

### 4.3 UI States & Error Handling (Anti-Slop R-27, C-4)
- **Loading State:** Visible status announcement inside data-driven chart containers (`Đang nạp dữ liệu thực nghiệm từ evidence_data.js...`) replaced immediately upon synchronous render completion.
- **Error State:** If `window.SFL_SLIDES_DATA` fails to load or fails schema validation, `deck.js` renders an accessible alert panel (icon + clear text, never color alone) naming the missing file (`slides/data/evidence_data.js`) and the exact command (`python scripts/build_slides_data.py`) to regenerate it. If `tv2_dlg_study_grid.png` fails to load (`onerror`), an explicit fallback panel names the expected source path and rebuild command.
- **Empty State:** If a chart series has zero points or a filter returns no rows, renders an explicit explanation and a `Hiển thị lại tất cả kịch bản` reset button.

### 4.4 Responsive & Accessibility Contract (R-03, R-32, R-39, R-40)
- **Breakpoints (content-driven, 3 states):**
  - `>= 1024px`: Full-viewport 16:9 presentation stage with compact bottom control rail (progress, slide index `01 / 09`, Appendix quick-jump pill group, Overview, Notes/Timer).
  - `680px to 1023px` (tablet / narrow laptop): Fluid 2-column to single-column slide reflow with internal scroll protection and zero horizontal overflow.
  - `< 680px` (mobile): Deliberate single-column vertical reading layout, stacked tables/charts, compact bottom navigation bar reserving bottom padding (`padding-bottom` + `env(safe-area-inset-bottom)`), minimum `44px x 44px` tap targets with `8px` spacing.
- **Keyboard & Focus:** Every control is native `<button>` or `<a href>`, `cursor: pointer` in base CSS, visible 2px high-contrast `:focus-visible` outline (`#0D665F` / `#111827`), `Esc` closes overview/notes/lightbox and returns focus to the triggering button.
- **Media Sizing (R-40):** `<img>` elements declare explicit `width`, `height`, and `aspect-ratio`; no render-blocking third-party scripts; hero visual uses `fetchpriority="high"` if present and never `loading="lazy"`.

### 4.5 Verification Plan
1. **Automated Unit Tests (`pytest tests/test_slides_bundle.py`):**
   - Verifies `build_slides_data.py` produces valid JS/JSON matching live `evidence/` numbers (`84.29`, `1.79`, `100.0`, `0.9429`, `0.0275`, `9/9`, `1.28 ms`).
   - Verifies `--portable` build outputs a self-contained HTML with zero external `http://` or `https://` asset dependencies.
   - Verifies zero em dashes (`—`) and zero forbidden AI buzzwords in slide HTML/JS copy.
2. **Real Browser Verification (Anti-Slop R-35):**
   - Open `slides/index.html` in live browser, inspect console for zero errors.
   - Click through every slide (01 to 09 and A1 to A3), every interactive control (Slide 03 pillar filters + step button, Slide 04 view toggle, Slide 05 attack scenario toggles, Slide 06 tamper inspector, Slide 07 X-ray lightbox open/Esc, Slide 08 S1-S4 scenario tabs, Overview modal `G`, Notes + Timer drawer `N`, Appendix jump `A`).
   - Verify desktop (1440x900), tablet (820x1024), mobile (390x844), and 200% zoom for zero overflow, zero clipping, and keyboard-only navigation.
   - Output the full 4-block Anti-Slop Delivery Gate PASS/FAIL report backed by recorded evidence.
