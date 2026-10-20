# TV1 - Crypto & SecAgg+ Lead: Implementation Status & TODO

> **Role**: Crypto Architecture & SecAgg+ Lead  
> **Directory Scope**: `src/crypto/`, `src/federation/server.py`, `src/federation/strategy/`  
> **Course**: NT219/NT2205 - Cryptography and Applications, UIT  
> **Topic**: 23 - Narrow Topic 1: Secure Federated Learning with SecAgg+, Multi-Layer Poisoning Robustness, and Post-Quantum ML-DSA-65 Provenance

---

## ✅ WHAT TV1 HAS IMPLEMENTED (COMPLETED)

### 1. Core Cryptographic Primitives (`src/crypto/`)

| File | Description | Key Features |
|------|-------------|--------------|
| `shamir_math.py` | Shamir's Secret Sharing over $\mathbb{Z}_p$ (Mersenne Prime $p = 2^{31}-1$) | • Split/recover secrets with threshold $(t=2, n=3)$<br>• Lagrange interpolation in finite field<br>• 1000 random reconstruction tests passing<br>• Extended GCD & modular inverse |
| `prg.py` | Cryptographic PRG using AES-256-CTR (NIST SP 800-38A) | • Deterministic expansion of seeds → float32 vectors (44,400 dims)<br>• Exact zero-cancellation: `PRG(s) - PRG(s) = 0.0`<br>• Memory zeroization via context manager<br>• NumPy & PyTorch tensor compatibility |
| `pairwise_masking.py` | SecAgg+ Double-Masking with ECDH X25519 | • X25519 key generation & ECDH shared secrets<br>• Pairwise seed derivation: $s_{ij} = \text{SHA256}(\text{ECDH} \parallel i \parallel j) \bmod p$<br>• Self-seed $b_i \xleftarrow{\$} \mathbb{Z}_p$<br>• Masked vector: $y_i = \Delta_i + \sum_{j>i} \text{PRG}(s_{ij}) - \sum_{j<i} \text{PRG}(s_{ji}) + \text{PRG}(b_i)$<br>• Shamir shares for dropout recovery<br>• **Tested**: 3-client pairwise cancellation = 0.0 error |

### 2. Server-Side SecAgg+ Orchestration (`src/federation/server.py`)

| Class | Responsibilities (Data Flows) |
|-------|-------------------------------|
| `SecAggServer` | **F8** Secure Aggregation: sum $y_i$<br>**F9** Dropout Unmasking: recover seeds via Shamir shares<br>**F10** Aggregate Norm Verify: $\Vert \Delta_{\text{agg}} \Vert_2 \le \|\mathcal{U}\| \cdot C$<br>**F11** Global Update: $w_{t+1} = w_t + \Delta_{\text{agg}} / \|\mathcal{U}\|$<br>**F14** Audit & Zeroization |
| `ClientState` | Per-client tracking: PK, masked vector, Shamir shares, status |
| `RoundManifest` | Round metadata for ML-DSA-65 signing (Flow F2) |
| `SecAggRoundResult` | Aggregation outcome with metrics |

### 3. Flower Strategy Integration (`src/federation/strategy/__init__.py`)

| Component | Description |
|-----------|-------------|
| `SecAggPlusStrategy` | Extends `flwr.server.strategy.FedAvg`<br>• `configure_fit()`: Dispatches RoundManifest (Flow F2)<br>• `aggregate_fit()`: Orchestrates F8–F11, calls TV3 validation gate (F12)<br>• `configure_evaluate()` / `aggregate_evaluate()`: Standard FL evaluation |
| `SecAggConfig` | Configuration: clipping bound $C=1.5$, norm max $=4.5$, threshold $t=2$ |
| `create_secagg_strategy()` | Factory with TV3 integration hooks:<br>• `validation_gate_fn` (TV3: Flow F12)<br>• `pqc_sign_fn` (TV3: ML-DSA-65 for F2/F13)<br>• `evidence_recorder_fn` (TV3: Corps D3, D7, D8) |

### 4. Tests (All Passing: 24/24)

| Test File | Coverage |
|-----------|----------|
| `test_shamir_math.py` | 8 tests: GCD, mod inverse, edge secrets, 1000 random reconstructions, all subsets |
| `test_prg.py` | 8 tests: determinism, distinct seeds, 44,400 dims, zero-cancellation (0.0 error), zeroization |
| `test_pairwise_masking.py` | 3 tests: ECDH agreement, 3-client cancellation (0.0 error), dropout recovery math |
| `test_config.py` | 6 tests: Mersenne prime, threshold, ToyCNN specs, robustness bounds, PQC specs |

---

## 📋 WHAT TV1 NEEDS TO DO (REMAINING TASKS)

### High Priority (Core Protocol)

| # | Task | Description | Dependencies |
|---|------|-------------|--------------|
| 1 | **Integrate with TV2's Client** | Ensure `src/federation/client.py` (TV2) produces correct `FitRes.metrics` format: `masked_vector_hex`, `self_seed_shares`, `pairwise_seed_shares`, `delta_norm`, `client_id` | TV2: `src/federation/client.py` |
| 2 | **End-to-End Round Test** | Write integration test simulating full round: 3 clients → server → aggregation → model update | TV2 client, TV3 validation gate (mock) |
| 3 | **Dropout Simulation Test** | Test Scenario 2: Client 3 (Huế) drops, clients 1&2 recover via Shamir shares | TV2 client dropout logic |
| 4 | **Evidence Schema for Corpus D3** | Define JSON schema for SecAgg+ execution evidence (round ID, cohort, norms, timings) | TV3: `src/infra/evidence.py` |

### Medium Priority (Robustness & Hardening)

| # | Task | Description |
|---|------|-------------|
| 5 | **Model Rollback in SecAggServer** | If TV3 validation gate rejects (F12), rollback `global_model` and `version_monotonic` |
| 6 | **Byzantine Client Handling** | Detect malformed masked vectors / invalid Shamir shares; mark client `BYZANTINE` |
| 7 | **Timing Side-Channel Mitigation** | Constant-time operations for seed recovery & PRG generation |
| 8 | **Large-Scale Stress Test** | Simulate 100+ rounds with random dropouts; verify zeroization & version monotonicity |

### Low Priority (Optimization & Extras)

| # | Task | Description |
|---|------|-------------|
| 9 | **Batch PRG Generation** | Optimize `generate_float_array` for multiple seeds (vectorized AES-CTR) |
| 10 | **Alternative Curve Support** | Document how to swap X25519 for P-256 or P-384 (not required for project) |
| 11 | **Formal Verification Notes** | Document invariants for potential ProVerif/Tamarin modeling |

---

## 🧮 ALGORITHMS TV1 MUST MASTER (LEARNING CHECKLIST)

### Cryptographic Foundations

| Algorithm | Source | Mastery Level | Notes |
|-----------|--------|---------------|-------|
| **Shamir's Secret Sharing** | Original paper (1979), $\mathbb{Z}_p$ adaptation | ✅ Implemented | Threshold $t=2$, $n=3$, Mersenne prime $p=2^{31}-1$. Lagrange interpolation at $x=0$. |
| **ECDH on Curve25519 (X25519)** | RFC 7748, Bernstein 2006 | ✅ Implemented | 32-byte scalar multiplication. Cofactor clearing handled by `cryptography` lib. |
| **AES-256-CTR as PRG** | NIST SP 800-38A | ✅ Implemented | Nonce = 0-block for determinism. Domain separation via SHA-256 key derivation. |
| **SHA-256 Domain Separation** | NIST SP 800-108 | ✅ Implemented | Prefixes: `SecAggPlus:ZpSeed:AES256Key:`, `SecAggPlus:PairwiseSeed:i:j` |

### SecAgg+ Protocol (Bonawitz et al., 2017 + SecAgg+ improvements)

| Component | Formula / Logic | Status |
|-----------|-----------------|--------|
| **Pairwise Masking** | $y_i = \Delta_i + \sum_{j \in \mathcal{U}, j > i} \text{PRG}(s_{ij}) - \sum_{j \in \mathcal{U}, j < i} \text{PRG}(s_{ji}) + \text{PRG}(b_i)$ | ✅ Implemented |
| **Cancellation Proof** | $\sum_i y_i = \sum_i \Delta_i + \sum_i \text{PRG}(b_i)$ (pairwise terms cancel) | ✅ Tested: 0.0 error |
| **Self-Mask Removal** | Server recovers $b_i$ via Shamir shares from survivors, subtracts $\text{PRG}(b_i)$ | ✅ Implemented |
| **Dropout Recovery** | For dropped $k$: survivors provide shares of $s_{ik}$; server recovers & removes $\text{PRG}(s_{ik})$ | ✅ Implemented & Tested |
| **Seed Derivation** | $s_{ij} = \text{int}(\text{SHA256}(\text{ECDH}_{ij} \parallel \min(i,j) \parallel \max(i,j))) \bmod p$ | ✅ Implemented |

### System Integration (Cross-Member)

| Flow | TV1 Responsibility | Integration Point |
|------|-------------------|-------------------|
| **F0/F1** | Key provisioning: generate X25519 keypairs, distribute PKs | TV2: Client generates own keypair |
| **F2** | Create `RoundManifest`; TV3 signs with ML-DSA-65 | TV3: `pqc_sign_fn(manifest)` |
| **F3** | Client verifies manifest signature before training | TV2: Client verifies ML-DSA-65 |
| **F6** | Client computes $y_i$ using `SecAggMasker` | TV2: `src/federation/client.py` |
| **F7** | Client sends $y_i$ + Shamir shares to server | TV2 → TV1 via Flower `FitRes.metrics` |
| **F8-F11** | Server executes full aggregation pipeline | TV1: `SecAggServer.perform_secure_aggregation()` |
| **F12** | Server calls TV3 validation gate; rollback if failed | TV3: `validation_gate_fn(model)` |
| **F13** | TV3 signs `ModelRelease` with ML-DSA-65 | TV3: `pqc_sign_fn(release_manifest)` |
| **F14** | Zeroize all seeds, record evidence to Corps D3, D7, D8 | TV3: `evidence_recorder_fn()` |

---

## 🔗 INTEGRATION NOTES (TV1 ↔ TV2 ↔ TV3)

### TV1 → TV2 (Client-Side Requirements)

TV2's `src/federation/client.py` **MUST** implement:

```python
# In FitRes.metrics, client must return:
{
    "client_id": "hospital_bach_mai",  # Matches HOSPITAL_CLIENTS config
    "masked_vector_hex": masked_vector.tobytes().hex(),  # float64 bytes
    "self_seed_shares": [{"x": 1, "y": 123}, {"x": 2, "y": 456}, {"x": 3, "y": 789}],
    "pairwise_seed_shares": {
        "2": [{"x": 1, "y": ...}, {"x": 2, "y": ...}, {"x": 3, "y": ...}],  # shares for s_12
        "3": [{"x": 1, "y": ...}, ...],  # shares for s_13
    },
    "delta_norm": float(np.linalg.norm(delta)),  # For server-side verification
}
```

**Client-side SecAgg+ flow (TV2 implements using TV1's `SecAggMasker`):**
1. `SecAggMasker(client_idx).generate_x25519_keypair()` → get `pk_bytes`
2. Exchange PKs with all peers (via server or P2P)
3. `masker.establish_pairwise_seeds({peer_idx: pk_bytes})`
4. Train locally → get $\Delta_i$ (float32)
5. Clip: `if norm > C: delta = delta * C / norm` (Flow F5 - TV3 bound)
6. `y_i = masker.compute_masked_vector(delta, active_cohort)`
7. `shares_b = masker.generate_self_seed_shares()`
8. `shares_s = {peer: masker.generate_pairwise_seed_shares(peer) for peer in cohort if peer != client_idx}`
9. Send `y_i`, shares to server
10. `masker.zeroize()` after round

### TV1 → TV3 (Server-Side Callbacks)

TV3 **MUST** provide three callback functions to `create_secagg_strategy()`:

```python
# 1. Validation Gate (Flow F12) - Corpus D7
def validation_gate_fn(candidate_model: np.ndarray) -> Tuple[bool, Dict[str, float]]:
    """
    Evaluate candidate model on held-out clean & trigger validation sets.
    Returns: (passed, metrics_dict)
    metrics_dict should contain: clean_acc, asr, acc_drop, ...
    """
    ...

# 2. ML-DSA-65 Signing (Flows F2, F13) - Corpus D8
def pqc_sign_fn(manifest: RoundManifest) -> bytes:
    """
    Sign manifest with ML-DSA-65 private key.
    Returns: signature bytes (3309 bytes for ML-DSA-65)
    """
    ...

# 3. Evidence Recording (Corps D3, D7, D8)
def evidence_recorder_fn(evidence: Dict[str, Any]) -> None:
    """
    Write evidence JSON to appropriate corpus directory:
    - evidence["corpus"] == "D3_secagg"  → evidence/d3_secagg/
    - evidence["corpus"] == "D7_robustness" → evidence/d7_robustness/
    - evidence["corpus"] == "D8_pqc" → evidence/d8_pqc/
    """
    ...
```

### Shared Contract (`src/common/config.py`)

**READ-ONLY for daily work.** Only modify with all 3 members' agreement.

Constants TV1 uses:
- `PRIME_MERSENNE_31 = 2**31 - 1`
- `THRESHOLD_T = 2`
- `NUM_CLIENTS_N = 3`
- `TOTAL_MODEL_PARAMS = 44400`
- `L2_NORM_CLIPPING_BOUND = 1.50`
- `SERVER_AGGREGATE_NORM_MAX = 4.50`

---

## 🏆 GOLDEN ABLATION SCENARIOS (TV1 RELEVANT)

| Scenario | TV1 Role | Expected Result |
|----------|----------|-----------------|
| **1. Baseline Plain FL** | SecAgg+ disabled (not TV1's problem) | DLG SSIM ≥ 0.85 |
| **2. SecAgg+ Shield & Dropout** | **Full SecAgg+ active**; Client 3 drops before unmasking | Surviving clients recover; DLG SSIM < 0.08 |
| **3. SecAgg+ under Backdoor** | SecAgg+ active; NO robustness (TV3 disabled) | Clean Acc ~83.8%, ASR > 90% (server blind) |
| **4. Full Architecture** | SecAgg+ + TV3 robustness (F5, F10, F12) + PQC | ASR ≤ 3.2%, Clean Acc ≥ 83.5%, Rollback 100% blocked |

---

## 📁 FILE STRUCTURE SUMMARY (TV1 OWNED)

```
src/
├── crypto/
│   ├── __init__.py
│   ├── shamir_math.py          ✅ Complete + tested
│   ├── prg.py                  ✅ Complete + tested
│   └── pairwise_masking.py     ✅ Complete + tested
├── federation/
│   ├── __init__.py
│   ├── server.py               ✅ Complete (SecAggServer)
│   ├── strategy/
│   │   ├── __init__.py         ✅ Complete (SecAggPlusStrategy)
│   └── inspectors/             (TV3: validation gate inspectors)
└── common/
    └── config.py               🔒 Shared contract (read-only)
```

---

## 🧪 HOW TO TEST TV1 COMPONENTS

```bash
# Run all TV1-related tests
cd /home/malus/Github/CryptographyProject-UIT
source .venv/bin/activate
python -m pytest tests/test_shamir_math.py tests/test_prg.py tests/test_pairwise_masking.py tests/test_config.py -v

# Quick sanity check
python -c "
from src.federation.server import create_server_with_random_model
from src.federation.strategy import create_secagg_strategy
import numpy as np
model = np.random.randn(44400).astype(np.float32) * 0.01
s = create_secagg_strategy(model)
print('TV1 stack OK')
"
```

---

## 📚 REFERENCES & SPECIFICATIONS

1. **SecAgg+**: Bonawitz et al., "Practical Secure Aggregation for Privacy-Preserving Machine Learning", CCS 2017 + SecAgg+ improvements (Bell et al.)
2. **Shamir SSS**: Shamir, "How to share a secret", CACM 1979
3. **X25519**: RFC 7748, Bernstein, "Curve25519: new Diffie-Hellman speed records", 2006
4. **AES-CTR PRG**: NIST SP 800-38A
5. **ML-DSA-65 (Dilithium3)**: NIST FIPS 204 (2024)
6. **Monotonic Counter**: NIST SP 800-193
7. **Course Plan**: `Ke_Hoach_Do_An_Mon_Hoc_12_Tuan_De_Tai_Hep_1.md`
8. **Topic Spec**: `Topic_23_Secure_Processing_Federated_Learning_HE_SecAgg_PQC_Revised.docx`

---

> **Last Updated**: 2026-10-20  
> **Next Review**: After TV2 client integration & TV3 validation gate hookup