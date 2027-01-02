# 🤖 AI AGENT OPERATIONAL MANIFESTO & SYSTEM CONTEXT

> **Target Audience:** All AI Coding Agents, LLM Pair Programmers, and Autonomous Subagents working on this repository.  
> **Course:** NT219 / NT2205 — Cryptography and Applications (Faculty of Computer Networks and Communications, University of Information Technology — VNU-HCM).  
> **Capstone Topic:** Topic 23 — Narrow Topic 1: *Secure Federated Learning Architecture using SecAgg+ Protocol, Multi-Layer Poisoning Robustness, and Post-Quantum ML-DSA Provenance*.

---

## 🎯 1. CORE MISSION & ARCHITECTURAL OVERVIEW

You are assisting a 3-student team in implementing and validating an end-to-end secure, robust, and post-quantum authenticated Federated Learning system for a healthcare consortium of 3 hospitals training on **MedMNIST (PneumoniaMNIST)**.

### 🏛️ The Three Architectural Pillars
1. **Pillar 1: SecAgg+ (Secure Aggregation Plus):**
   - In-processing privacy protection preventing gradient leakage.
   - Pairwise masking via ECDH X25519 (`cryptography` library) + AES-256-CTR PRG.
   - Double-masking with Shamir's Secret Sharing over finite prime field $\mathbb{Z}_p$ ($p = 2^{521} - 1$ for 256-bit SecAgg+ seeds; Mersenne prime $p = 2^{31} - 1$ kept for reference Shamir unit tests) and threshold $(t=2, n=3)$.
   - Robust unmasking when a client drops out (Client Dropout Resilience).
2. **Pillar 2: Multi-Layer Poisoning Robustness:**
   - Overcomes the "Cryptographic Paradox" (where SecAgg+ blinds the server from inspecting individual gradients).
   - **Client-Side (Flow F5):** Local $L_2$ norm clipping ($\Vert \Delta_i \Vert_2 \le C = 1.50$) to neutralize Constrain-and-Scale amplification ($\gamma = 10$).
   - **Server-Side Unmasking (Flow F10):** Aggregate norm verification ($\Vert \Delta_{\text{agg}} \Vert_2 \le |\mathcal{U}| \cdot C = 3 \times 1.5 = 4.5$).
   - **Server-Side Release (Flow F12):** Independent Held-out Validation Gate on clean & trigger validation sets. Reject & Rollback if Backdoor ASR $> 5\%$.
3. **Pillar 3: Post-Quantum Control Plane (NIST FIPS 204):**
   - Uses pure Python `dilithium-py` implementing **ML-DSA-65** (Dilithium3, NIST Security Level 3).
   - Signs `RoundManifest` (Flow F2) and `ModelRelease` (Flow F13).
   - Enforces Monotonic Version Counter (NIST SP 800-193) to eliminate Model Rollback Attacks.

---

## ⛔ 2. CRITICAL SYSTEM CONSTRAINTS (HARD RULES FOR AGENTS)

Any AI Agent working on this codebase **MUST STRICTLY COMPLY** with the following constraints:

1. **CPU-ONLY EXECUTION (NO GPU ASSUMPTIONS):**
   - The entire pipeline is designed to execute 100% on standard laptop CPUs.
   - Model is `ToyCNN` (modernized LeNet-5): exactly **44,400 float32 parameters** ($\approx 173.44\text{ KB}$ flat vector). Do **NOT** replace it with ResNet or larger backbones.
   - Dataset is **MedMNIST PneumoniaMNIST (28x28 grayscale, ~5 MB)**.
2. **ABSOLUTE BAN ON HOMOMORPHIC ENCRYPTION (CKKS / BFV / BGV):**
   - Do **NOT** install, suggest, or introduce TenSEAL, Pyfhel, or Microsoft SEAL.
   - Homomorphic Encryption was explicitly discarded due to 25–30x ciphertext expansion (~5 MB/round) and severe CPU computational latency.
3. **PURE PYTHON PQC DEPENDENCY:**
   - Always use `dilithium-py` for ML-DSA-65. Do **NOT** introduce C/C++ native extensions requiring Visual Studio Build Tools / GCC compilation.
4. **CONTRACT-FIRST FROZEN INTERFACES:**
   - `src/common/config.py` is the single source of truth for global constants ($p = 2^{31}-1$, $C=1.5$, $t=2, n=3$, model dimensions).
   - Do **NOT** modify or add ad-hoc constants outside `src/common/config.py`.
5. **EVIDENCE RETENTION OVER CONSOLE LOGS:**
   - Never write disposable scripts that merely print outputs to standard out.
   - Experimental metrics must be structured and saved to `evidence/` as JSON matching the schemas for Corpora D1, D2, D3, D6, D7, and D8.

---

## 👥 3. CODE OWNERSHIP & TEAM BOUNDARIES

To avoid merge conflicts, code is strictly partitioned among the 3 team members. When generating code, identify which member's domain you are modifying and stay strictly within their directory bounds:

| Member | Title | Assigned Directory Scope | Core Deliverables |
| :--- | :--- | :--- | :--- |
| **TV1** *(Lead)* | **Crypto & SecAgg+ Lead** | `src/crypto/`<br>`src/federation/server.py`<br>`src/federation/strategy/` | Shamir Secret Sharing in $\mathbb{Z}_p$, ECDH X25519 pairwise masking, AES-256-CTR PRG, SecAgg+ Flower strategy, Dropout unmasking. |
| **TV2** | **ML Pipeline & Attacks** | `src/ml/`<br>`src/attacks/`<br>`src/federation/client.py`<br>`scripts/` | MedMNIST Non-IID loader ($\alpha=0.5$), Toy CNN PyTorch model, Local SGD trainer, DLG gradient inversion (SSIM $\ge 0.85$), Backdoor Trojan ($\gamma=10$, ASR $\ge 90\%$). |
| **TV3** | **Infra, Robustness & PQC** | `src/pqc/`<br>`src/robustness/`<br>`src/infra/`<br>`docker/`<br>`evidence/` | ML-DSA-65 wrapper, $L_2$ clipping bound, Aggregate Norm check, Held-out Validation Gate, JSON Evidence recorders, Docker Compose cluster. |

> 🔒 **Shared Contract:** `src/common/config.py` is read-only for daily tasks. Only update when all 3 members agree on new protocol constants.

---

## 🔁 4. THE 15 DATA FLOWS (F0 → F14) QUICK REFERENCE

When implementing modules or debugging data passing between nodes, adhere to these standard flows:

- **F0 (Provisioning & Keys):** TV3 generates ML-DSA-65 keys and hospital nodes generate ECDH X25519 pairs.
- **F1 (Enrollment):** 3 Hospitals register metadata with the Orchestrator.
- **F2 (Round Manifest Dispatch):** Server compiles manifest (Round ID, Model Hash, $C=1.5$), TV3 signs with ML-DSA-65.
- **F3 (Model Download & Verify):** Clients receive model $w_t$ and manifest, verify ML-DSA-65 signature before proceeding.
- **F4 (Local Training):** TV2 trains Toy CNN locally (3 epochs, batch 32, $\text{lr}=0.01$).
- **F5 (Update Extract & L2 Clip):** TV2/TV3 extract $\Delta_i$ and clip $\Vert \Delta_i \Vert_2 \le 1.50$.
- **F6 (SecAgg+ Masking):** TV1 applies pairwise mask $P_{ij}$ and self-mask $b_i$, splits seeds into Shamir shares ($t=2, n=3$).
- **F7 (Protected Upload):** Hospital uploads masked vector $y_i$ to Orchestrator.
- **F8 (Secure Aggregation):** Server sums masked vectors; pairwise masks cancel out to $\mathbf{0}$.
- **F9 (Dropout Unmasking):** If a client drops, surviving clients send Shamir shares of the dropped client's pairwise seeds and their own self-seeds.
- **F10 (Aggregate Norm Verify):** TV3 verifies $\Vert \Delta_{\text{agg}} \Vert_2 \le |\mathcal{U}| \cdot C$.
- **F11 (Global Optimization):** TV1 updates global model $w_{t+1} = w_t + \Delta_{\text{agg}} / |\mathcal{U}|$.
- **F12 (Validation Gate):** TV3 evaluates candidate model on held-out clean & trigger validation sets. Reject if ASR $> 5\%$.
- **F13 (Model Release & Signing):** TV1/TV3 pack checkpoint, increment `version_monotonic`, sign with ML-DSA-65.
- **F14 (Audit & Zeroization):** TV3 records execution metrics to Evidence Corpus; zeroize secret seeds in RAM.

---

## 🏆 5. THE 4 GOLDEN ABLATION SCENARIOS (EVALUATION MATRIX)

All experimental benchmarks and live demo scripts (`scripts/demo_attack_defense.py`) must align with these 4 scenarios:

1. **Scenario 1 (Baseline Plain FL under DLG):**
   - No SecAgg+, no clipping.
   - Attack: DLG gradient inversion on single image ($B=1$).
   - Expected Result: SSIM $\ge 0.85$, PSNR $\ge 22\text{ dB}$ (Chest X-ray visibly reconstructed).
2. **Scenario 2 (SecAgg+ Shield & Dropout Recovery):**
   - SecAgg+ active, TW Huế drops before unmasking.
   - Surviving nodes unmask successfully; DLG inversion collapses to pure noise (SSIM $< 0.08$).
3. **Scenario 3 (SecAgg+ under Backdoor Trojan Attack):**
   - SecAgg+ active, but NO Poisoning Robustness defenses.
   - TW Huế injects 3x3 pixel trigger with Constrain-and-Scale ($\gamma=10$).
   - Expected Result: Backdoor ASR reaches $> 90\%$ (measured `100.0%`, Clean Acc drops to `68.11%`) because the server is blind to individual updates.
4. **Scenario 4 (Full Proposed Architecture):**
   - SecAgg+ + Multi-Layer Robustness (F5 + F10 + F12) + PQC ML-DSA-65 Control Plane.
   - Expected Result: Backdoor ASR crushed to $\le 3.2\%$, Clean Acc preserved ($\ge 83.5\%$), Tamper & Rollback attacks 100% blocked.

---

## 💻 6. CODING CONVENTIONS & AGENT CHECKLIST

When writing or refactoring code in this repository:

- [ ] **Type Hints:** Use explicit type hints (`typing.Dict`, `typing.Tuple`, `torch.Tensor`, `np.ndarray`).
- [ ] **Mathematical Docstrings:** Detail the mathematical formula and algorithm source in module docstrings.
- [ ] **No Hardcoded Secrets or Seeds:** Derive seeds via cryptographic RNG or CSPRNG (`os.urandom`, `secrets`).
- [ ] **Memory Zeroization:** Sensitive buffers holding secret shares or keys must be explicitly zeroized prior to garbage collection.
- [ ] **Deterministic Unit Testing:** Provide unit tests in `tests/` verifying mathematical correctness (e.g. 1000 random Lagrange interpolations on $\mathbb{Z}_p$, parameter counts matching 44,400).
- [ ] **Test Execution:** Run tests using `python -m unittest discover tests` or `pytest tests/`.

---

## 🌿 7. GIT BRANCHING DISCIPLINE FOR AGENTS

- **Never commit directly to `main` or `develop`.**
- Route tasks to the corresponding branch:
  - TV1 tasks: `feature/tv1-crypto`
  - TV2 tasks: `feature/tv2-ml-attacks`
  - TV3 tasks: `feature/tv3-infra-pqc`
- Use Conventional Commits: `feat(...)`, `fix(...)`, `docs(...)`, `test(...)`, `refactor(...)`.
