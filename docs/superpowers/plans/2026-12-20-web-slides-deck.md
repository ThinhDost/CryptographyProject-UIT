# Offline Interactive Web Slide Deck Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 100% offline, interactive 16:9 HTML/CSS/JS presentation deck (9 main slides targeting 6m 40s + 3 hidden Q&A appendix slides for supporters) representing the entire 3-member capstone team (TV1, TV2, TV3) with real evidence synced from `evidence/`.

**Architecture:** A deterministic Python script (`scripts/build_slides_data.py`) reads real JSON files from `evidence/` and protocol constants from `src/common/config.py`, validates `data_source == "real"`, emits an offline JS bundle (`slides/data/evidence_data.js`), copies the real DLG study PNG (`1440x1260`), and optionally generates a single-file portable HTML (`slides/dist/sfl_defense_deck.html`). The deck splits cleanly into semantic HTML (`slides/index.html`), Editorial Clinical Folio CSS (`slides/styles.css`), pure SVG diagram and chart modules (`slides/js/diagrams.js`, `slides/js/charts.js`), and the presentation controller (`slides/js/deck.js`).

**Tech Stack:** Vanilla HTML5, CSS3, ES6 JavaScript (no external CDN, no build framework, works over `file://`), Python 3.12+ (`pytest` for automated tests).

**Spec:** [docs/superpowers/specs/2026-12-20-web-slides-design.md](../../specs/2026-12-20-web-slides-design.md)

## Global Constraints

- **Whole-team scope:** Content represents all 3 team members equally (TV1 SecAgg+ & Flower Strategy, TV2 MedMNIST/ToyCNN & DLG/Backdoor Attacks, TV3 Multi-Layer Robustness & PQC/Infra) in a unified team voice ("nhóm").
- **Zero contract edits:** Do not modify `src/common/config.py`, `src/crypto/`, `src/ml/`, or `src/attacks/`.
- **Offline `file://` execution:** Zero external `http://` or `https://` fonts, scripts, stylesheets, or images; all data loads via `slides/data/evidence_data.js` (`window.SFL_SLIDES_DATA`).
- **Anti-Slop Design Read & Dials:** Editorial Clinical-Paper style, **ENERGY 2 / RHYTHM 3 / MOTION 2**.
- **Anti-Slop Palette (WCAG AA verified >= 5.30:1):** `--bg-paper: #F7F6F2`, `--bg-sheet: #FFFFFF`, `--ink: #111827`, `--ink-muted: #4B5563`, `--border-ui: #57534E`, `--teal: #0D665F`, `--teal-tint: #E6F4F1`, `--crimson: #B91C1C`, `--crimson-tint: #FEE2E2`, `--ochre: #92400E`, `--ochre-tint: #FEF3C7`.
- **Anti-Slop Copy & UI Hard Gates:** Zero em dashes (`—`), zero decorative emoji, zero forbidden AI buzzwords, zero nested boxes, zero eyebrow pill above H1, zero placebo controls, `cursor: pointer` on all native interactive elements, visible `:focus-visible`, `44px x 44px` minimum tap targets, `@media (prefers-reduced-motion: reduce)`, and real loading/error/empty states.
- **Real media dimensions (R-40):** `slides/assets/tv2_dlg_study_grid.png` is `1440x1260`; `<img>` declares explicit `width="1440" height="1260"`.

## Review Focus

- Missing or corrupted `slides/data/evidence_data.js` when opened offline must show an actionable Vietnamese error banner with the exact rebuild command (`python scripts/build_slides_data.py`), never blank slides or uncaught TypeError crashes.
- Broken image path (`tv2_dlg_study_grid.png` deleted or moved) must trigger a clean non-color-only fallback panel instead of a broken image icon.
- Keyboard shortcuts (`ArrowLeft`, `ArrowRight`, `Space`, `G`, `A`, `N`, `Escape`) must not hijack keypresses while a button/tab is being activated or trap focus when modals/drawers close (focus must return to the trigger button).
- Mobile (`390x844`), tablet (`820x1024`), and `200%` desktop zoom must reflow with zero horizontal overflow (`scrollWidth <= clientWidth`), zero clipped text, and `>= 44px` tap targets.
- Portable single-file HTML (`--portable`) must remain 100% self-contained with zero external URLs and zero em dashes anywhere in rendered output.

---

### Task 1: Evidence Data Sync & Portable Bundler

**Files:**
- Create: `scripts/build_slides_data.py`
- Create: `slides/data/evidence_data.js` (generated)
- Create: `slides/assets/tv2_dlg_study_grid.png` (copied from `evidence/d6_privacy_attacks/dlg_medmnist/tv2_dlg_study_grid.png`)
- Test: `tests/test_slides_bundle.py`

**Interfaces:**
- Consumes: `src/common/config.py`, `evidence/ablation/ablation_results.json`, `evidence/ablation/tv2_trimmed_mean_baseline.json`, `evidence/d3_secagg/corpus_d3_secagg.json`, `evidence/d6_privacy_attacks/tv2_dlg_study.json`, `evidence/d6_privacy_attacks/dlg_medmnist/tv2_dlg_study_grid.png`, `evidence/d7_robustness_poisoning/tv3_gate_admit.json`, `evidence/d7_robustness_poisoning/tv3_gate_reject.json`, `evidence/d8_pqc_provenance/corpus_d8_pqc_provenance.json`, `evidence/d8_pqc_provenance/tv2_tamper_rollback_attacks.json`.
- Produces:
  - `collect_slides_data(repo_root: Path) -> dict` returning top-level keys `meta`, `contract`, `ablation`, `secagg_d3`, `dlg_d6`, `trimmed_mean`, `pqc_d8`, `he_reference_baseline`.
  - `write_slides_bundle(repo_root: Path) -> tuple[Path, Path]` writing `slides/data/evidence_data.js` (`window.SFL_SLIDES_DATA = ...;`) and copying `slides/assets/tv2_dlg_study_grid.png`.
  - `build_portable_html(repo_root: Path, output_path: Path | None = None) -> Path` writing a single self-contained HTML file with inlined CSS, JS, data, and Base64 PNG.

- [ ] **Step 1: Write failing tests for data extraction, validation, and bundle generation**

Create `tests/test_slides_bundle.py` with tests:
- `test_collect_slides_data_matches_real_evidence()`: asserts `contract["total_model_params"] == 44400`, `contract["param_vector_bytes"] == 177600`, `contract["seed_field_prime_bits"] == 521`, `ablation["scenarios"][3]["final_test_clean_acc"] == 84.29`, `ablation["scenarios"][3]["final_test_asr"] == 1.79`, `ablation["scenarios"][2]["final_test_asr"] == 100.0`, `dlg_d6["summary"]["A_plain_init_InvertingGradients"]["ssim_mean"] == 0.9429`, `dlg_d6["summary"]["C_secagg_masked_upload_InvertingGradients"]["ssim_mean"] == 0.0275`, `dlg_d6["summary"]["D_secagg_aggregate_of_3_InvertingGradients"]["ssim_mean"] == 0.4149`, `pqc_d8["tamper_rollback"]["blocked"] == 9`, `pqc_d8["tamper_rollback"]["total"] == 9`, `trimmed_mean["compatible_with_secagg"] is False`.
- `test_write_slides_bundle_creates_offline_js_and_image(tmp_path)`: runs `write_slides_bundle` targeting a temp copy or real repo, checks `evidence_data.js` starts with `window.SFL_SLIDES_DATA = `, parses JSON payload cleanly, verifies PNG dimensions `1440x1260`.
- `test_collect_slides_data_rejects_missing_evidence_file(tmp_path)`: verifies `FileNotFoundError` is raised cleanly when an expected evidence JSON is absent.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_slides_bundle.py -v`
Expected: FAIL (`ModuleNotFoundError` for `scripts.build_slides_data`).

- [ ] **Step 3: Implement `scripts/build_slides_data.py`**

Implement `collect_slides_data(repo_root: Path) -> dict`, `write_slides_bundle(repo_root: Path, slides_dir: Path | None = None) -> tuple[Path, Path]`, `build_portable_html(repo_root: Path, output_path: Path | None = None) -> Path`, and CLI `main()` supporting `--portable`. Ensure `he_reference_baseline` explicitly tags its `source_type: "literature_baseline_readme_2_1"` (never `"real_measured"`).

- [ ] **Step 4: Run builder and tests to verify PASS**

Run: `.\.venv\Scripts\python.exe scripts/build_slides_data.py`
Run: `.\.venv\Scripts\pytest.exe tests/test_slides_bundle.py -v`
Expected: `slides/data/evidence_data.js` and `slides/assets/tv2_dlg_study_grid.png` created; all tests PASS.

- [ ] **Step 5: Commit Task 1**

Run: `git add scripts/build_slides_data.py slides/data/evidence_data.js slides/assets/tv2_dlg_study_grid.png tests/test_slides_bundle.py; git commit -m "feat(slides): add offline evidence data bundler and unit tests"`

---

### Task 2: Clinical Folio Design System & Semantic Slide Shell

**Files:**
- Create: `slides/styles.css`
- Create: `slides/index.html`
- Modify: `tests/test_slides_bundle.py` (add HTML semantics & Anti-Slop copy gate tests)

**Interfaces:**
- Consumes: `slides/data/evidence_data.js`, `slides/assets/tv2_dlg_study_grid.png`.
- Produces:
  - Semantic slide `<section class="slide" data-slide-id="..." data-kind="main|appendix" data-pacing-sec="...">` for IDs `s01`..`s09` and `a01`..`a03`.
  - Mount containers for diagrams & charts:
    - `#diagram-paradox` (Slide 02)
    - `#diagram-architecture` (Slide 03)
    - `#chart-he-vs-secagg` (Slide 04)
    - `#diagram-funnel` (Slide 05)
    - `#chart-pqc-overhead` and `#diagram-pqc-flow` (Slide 06)
    - `#table-pqc-summary` (Slide 07)
    - `#chart-ablation` and `#ablation-round-note` (Slide 08)
    - `#table-d3-cases` (Appendix A1)
    - `#chart-appendix-limits` (Appendix A2)
    - `#table-pqc-full` (Appendix A3)
  - Global chrome hooks: `#deck-error-banner`, `#deck-status-live`, `#overview-dialog`, `#notes-drawer`, `#lightbox-dialog`, `#timer-display`, `#slide-counter`, `#progress-fill`.

- [ ] **Step 1: Write failing structural and Anti-Slop tests for `slides/index.html` and `slides/styles.css`**

Append tests to `tests/test_slides_bundle.py`:
- `test_slide_html_semantics_and_mount_points()`: checks `<html lang="vi">`, unique `<title>`, landmarks (`<header>`, `<nav>`, `<main>`, `<footer>`), single `<h1>`, 9 `data-kind="main"` slides, 3 `data-kind="appendix"` slides, explicit `width="1440"` and `height="1260"` on `tv2_dlg_study_grid.png`, zero `http://`/`https://` external script/link/img URLs, and all required mount container IDs exist.
- `test_no_antislop_violations_in_slide_files()`: asserts zero em dash (`—`) characters and zero forbidden AI buzzwords (`AI Powered`, `Next Generation`, `Revolutionary`, `Seamless`, `Cutting Edge`, `Effortless`) across `slides/index.html`, `slides/styles.css`, and `slides/js/*.js`.

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\pytest.exe tests/test_slides_bundle.py -v`
Expected: FAIL (`FileNotFoundError` for `slides/index.html`).

- [ ] **Step 3: Implement `slides/styles.css` and `slides/index.html`**

- In `slides/styles.css`:
  - Define exact verified WCAG AA `:root` tokens (`#F7F6F2`, `#FFFFFF`, `#111827`, `#4B5563`, `#57534E`, `#0D665F`, `#E6F4F1`, `#B91C1C`, `#FEE2E2`, `#92400E`, `#FEF3C7`).
  - Set `cursor: pointer` once in the base CSS layer on all enabled interactive elements (`button`, `a[href]`, `[role="tab"]`), `cursor: not-allowed` on `:disabled`.
  - Implement 9 genuinely distinct slide layout compositions (RHYTHM 3) with editorial hairline rules, sharp `4px` flow tags, and zero nested boxes.
  - Implement 3 responsive layout states (`>= 1024px` 16:9 presentation stage, `680px–1023px` adaptive two-to-one reflow, `< 680px` vertical reading reflow with `>= 44px` tap targets, `8px` spacing, bottom safe-area padding, zero horizontal overflow).
  - Add visible high-contrast `:focus-visible`, `@media (prefers-reduced-motion: reduce)`, and `@media print` 16:9 landscape PDF pagination.
- In `slides/index.html`:
  - Author all 9 main slides (`s01`–`s09`) and 3 Q&A appendix slides (`a01`–`a03`) in clear, concise Vietnamese with standard English technical terms, representing the entire 3-member team (TV1, TV2, TV3) equally.
  - Include real speaker notes (`data-notes` or structured script blocks) calibrated to 6m 40s total, plus error/loading/empty banners and accessible `<dialog>` / modal structures.

- [ ] **Step 4: Run tests to verify PASS**

Run: `.\.venv\Scripts\pytest.exe tests/test_slides_bundle.py -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 2**

Run: `git add slides/index.html slides/styles.css tests/test_slides_bundle.py; git commit -m "feat(slides): add Clinical Folio styles and 12-slide semantic deck shell"`

---

### Task 3: Interactive Architectural Diagrams (`slides/js/diagrams.js`)

**Files:**
- Create: `slides/js/diagrams.js`

**Interfaces:**
- Consumes: `window.SFL_SLIDES_DATA`, mount containers `#diagram-paradox`, `#diagram-architecture`, `#diagram-funnel`, `#diagram-pqc-flow`.
- Produces: `window.SFLDiagrams = { renderParadox(el, data, activeThreat), renderArchitecture(el, data, state), renderFunnel(el, data, scenarioKey), renderPqcFlow(el, data, attackKey) }`.

- [ ] **Step 1: Implement `slides/js/diagrams.js`**

Build four focused SVG renderers (no external libraries, accessible `<svg role="img" aria-label="...">` + structured HTML legend/captions with text+color status labels):
1. `renderParadox(el, data, activeThreat)`: Slide 02 interactive Cryptographic Paradox cycle showing how SecAgg+ breaks DLG (`0.9429 -> 0.0275`) while blinding server-side gradient inspection (`ASR -> 100%`), highlighting whichever threat row (`dlg`, `backdoor`, `pqc`) is selected.
2. `renderArchitecture(el, data, state)`: Slide 03 full-width 3-hospital (`Bạch Mai`, `Chợ Rẫy`, `TW Huế`) to Orchestrator F0–F14 architecture SVG supporting pillar filter (`all`, `pillar1`, `pillar2`, `pillar3`) and sequential walkthrough stage (`0`..`4` covering `F0-F3`, `F4-F7`, `F8-F10`, `F11-F14`).
3. `renderFunnel(el, data, scenarioKey)`: Slide 05 horizontal F5 (`L2 <= 1.50`) -> F10 (`Agg Norm <= 4.50`) -> F12 (`Val ASR <= 5%`, 524 held-out images) funnel with real simulation states (`skip_clip`: gamma=10 update caught at F10 with real Round 10 rejection note; `stealth_clip`: clipped backdoor caught at F12 with real Rounds 2/5/8 rejection notes).
4. `renderPqcFlow(el, data, attackKey)`: Slide 06 F2 (`RoundManifest`) and F13 (`ModelRelease`) ML-DSA-65 + Monotonic Counter diagram highlighting exact defense check triggered for selected real attack (`T1_tamper_clipping_bound`, `T3_bitflip_signature`, `R3_rollback_after_restart`, `R4_domain_separation`).

- [ ] **Step 2: Run Anti-Slop static check via pytest**

Run: `.\.venv\Scripts\pytest.exe tests/test_slides_bundle.py::test_no_antislop_violations_in_slide_files -v`
Expected: PASS (zero em dashes or buzzwords in `slides/js/diagrams.js`).

- [ ] **Step 3: Commit Task 3**

Run: `git add slides/js/diagrams.js; git commit -m "feat(slides): add interactive SVG architecture, paradox, funnel, and PQC diagrams"`

---

### Task 4: Data-Driven SVG Charts (`slides/js/charts.js`)

**Files:**
- Create: `slides/js/charts.js`

**Interfaces:**
- Consumes: `window.SFL_SLIDES_DATA`, mount containers `#chart-he-vs-secagg`, `#chart-pqc-overhead`, `#chart-ablation`, `#chart-appendix-limits`, `#table-pqc-summary`, `#table-d3-cases`, `#table-pqc-full`.
- Produces: `window.SFLCharts = { renderHeVsSecAgg(el, data, mode), renderPqcOverhead(el, data), renderAblation(el, noteEl, data, filterKey, onReset), renderAppendixLimits(el, data), renderAuditTables(data) }`.

- [ ] **Step 1: Implement `slides/js/charts.js`**

Build pure SVG charts strictly from `window.SFL_SLIDES_DATA` (with clear question titles, >= 3:1 adjacent contrast, and explicit empty-state handling):
1. `renderHeVsSecAgg(el, data, mode)`: Slide 04 toggleable view between `bandwidth_latency` (proportional SVG bars contrasting measured `173.44 KB` / `1.28 ms` SecAgg+ vs `~5,000 KB` / `15–20 s` CKKS literature baseline from `README.md` Section 2.1, explicitly labelled by source) and `dropout_d3` (4-case D3 recovery/fail-closed visual).
2. `renderPqcOverhead(el, data)`: Slide 06 proportional payload bar (`3,309 B` ML-DSA-65 signature = `1.86%` of `177,600 B` model vector) + CPU timing horizontal bars (`Keygen 14.45 ms`, `Verify 12.71 ms`, `Sign 72.57 ms`).
3. `renderAblation(el, noteEl, data, filterKey, onReset)`: Slide 08 dual-panel SVG chart (Clean Accuracy % and Backdoor ASR % across Rounds 1 to 10 from `ablation_results.json`), supporting `all`, `scenario_1`, `scenario_2`, `scenario_3`, `scenario_4`, marking S4 rejection events (`R2/R5/R8: REJECT F12`, `R10: REJECT F10`), and rendering an actionable empty state with reset button if no series matches.
4. `renderAppendixLimits(el, data)`: Appendix A2 SVG bar comparison of D6 SSIM (`Plain Init 0.9429`, `Plain Trained 0.9266`, `Aggregate of 3: 0.4149`, `SecAgg+ Masked: 0.0275`) paired with `tv2_trimmed_mean_baseline.json` Plain FL vs SecAgg+ compatibility comparison.
5. `renderAuditTables(data)`: Populates `#table-pqc-summary` (Slide 07), `#table-d3-cases` (Appendix A1), and `#table-pqc-full` (Appendix A3) strictly from `window.SFL_SLIDES_DATA`.

- [ ] **Step 2: Run Anti-Slop static check via pytest**

Run: `.\.venv\Scripts\pytest.exe tests/test_slides_bundle.py -v`
Expected: PASS.

- [ ] **Step 3: Commit Task 4**

Run: `git add slides/js/charts.js; git commit -m "feat(slides): add data-driven SVG charts and real evidence tables"`

---

### Task 5: Presentation Engine, Portable Build, Tests & Live Browser Verification

**Files:**
- Create: `slides/js/deck.js`
- Create: `slides/dist/sfl_defense_deck.html` (generated via `--portable`)
- Modify: `tests/test_slides_bundle.py` (add portable HTML self-containment test)

**Interfaces:**
- Consumes: `window.SFL_SLIDES_DATA`, `window.SFLDiagrams`, `window.SFLCharts`, DOM hooks from `slides/index.html`.
- Produces: Full interactive slide deck + portable single-file HTML backup + full Anti-Slop Delivery Gate verification report.

- [ ] **Step 1: Add failing test for `--portable` self-contained export**

Add `test_build_portable_html_is_self_contained(tmp_path)` to `tests/test_slides_bundle.py` verifying:
- Output file exists and contains inlined CSS, JS, `SFL_SLIDES_DATA`, and `data:image/png;base64,`.
- Zero external `http://` or `https://` `<script>`, `<link>`, or `<img>` URLs.
- Zero em dashes (`—`).

- [ ] **Step 2: Implement `slides/js/deck.js`**

Implement:
- Schema validation of `window.SFL_SLIDES_DATA`; on missing/invalid data, display `#deck-error-banner` with Vietnamese recovery instructions and `python scripts/build_slides_data.py` without throwing uncaught errors.
- Image `onerror` fallback on `#img-dlg-grid` replacing broken image with explicit source path & rebuild instruction.
- Slide state & URL hash sync (`#s01`..`#s09`, `#a01`..`#a03`), keyboard navigation (`ArrowRight`/`ArrowLeft`/`Space`/`Home`/`End`/`G`/`A`/`N`/`Escape`) that respects active interactive controls and returns focus cleanly when closing Overview (`G`), Notes (`N`), or Lightbox modals.
- Presenter Notes & Pacing Timer (`N`): shows current slide talking points + target pacing, Start/Pause/Reset timer buttons, subtle non-color-only caution text (`Đã vượt 7:00, cần rút gọn về Slide 09`) once elapsed exceeds 7 minutes.
- Wire all interactive controls across Slides 02, 03, 04, 05, 06, 07, 08, 09 and Appendix A1–A3 to `SFLDiagrams` and `SFLCharts`.

- [ ] **Step 3: Generate portable HTML and run full Python test suite**

Run: `.\.venv\Scripts\python.exe scripts/build_slides_data.py --portable`
Run: `.\.venv\Scripts\pytest.exe tests/test_slides_bundle.py -v`
Expected: All tests PASS and `slides/dist/sfl_defense_deck.html` generated cleanly.

- [ ] **Step 4: Live browser verification & Anti-Slop Delivery Gate (R-35)**

Serve `slides/` briefly or open `slides/index.html` in the live browser subagent (and also verify `file://` / portable behavior), check console for zero errors, click through every slide (01–09, A1–A3) and every interactive control (Slide 02 threat toggles, Slide 03 pillar filters + walkthrough step, Slide 04 HE/Dropout view toggle, Slide 05 attack simulations, Slide 06 tamper inspector, Slide 07 X-ray lightbox open/Esc, Slide 08 S1–S4 tabs, Overview `G`, Notes+Timer `N`, Appendix `A`), verify desktop `1440x900`, tablet `820x1024`, mobile `390x844`, and `200%` zoom, and record element-by-element evidence for the 4-block Anti-Slop Delivery Gate.

- [ ] **Step 5: Run `graphify update .` and commit final task**

Run: `graphify update .`
Run: `git add slides/js/deck.js slides/dist/sfl_defense_deck.html tests/test_slides_bundle.py; git commit -m "feat(slides): complete interactive deck engine, portable export, and verification"`
