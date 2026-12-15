# OminiX DS4F Ascend

Pure-Rust + standalone Ascend C (`dav-c220-vec`) inference engine for **DeepSeek-V4.1-Flash** — supporting **both** official upstream **`DeepSeek-V4.1-Flash-1214`** (`FP8_E4M3` + `MXFP4` + `F8_E8M0` loaded directly via on-the-fly MSE-optimal Group-32 INT4 W4A16 ND repacking, `max_model_len=110,464`, zero `msmodelslim`) and **`DeepSeek-V4.1-Flash-1017-w4a8`** (`492.49 GiB` W4A8/W8A8/BF16 + `188.84 GiB` CPU-offloaded Engram) on **8× Huawei Ascend 910B1** (Atlas 800T A2, CANN `9.3.0`) — **zero Python, zero PyTorch, zero Triton, zero Docker**, with **100% byte-identical deterministic inference** by default (`HCCL_DETERMINISTIC=true`, `DSpark MTP K=5 == K=0`, cross-topology `APC cold == warm`).

The Ascend counterpart to [OminiX-ds4f-cluster](https://github.com/OminiX-ai/OminiX-ds4f-cluster) (Apple Silicon MLX/Metal).

- **Crate guide:** [deepseek-v41-ascend/README.md](deepseek-v41-ascend/README.md)
- **Architecture guide:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Full 127-Task Coding Agent Benchmark Reference & Raw CSVs:** [docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md)
  - **`1214` Native FP8 + MXFP4 Group-32 W4A16 (`20261214`):** [TB2.1](docs/benchmarks/tb21_1214_native_oasp_low_20261214.csv) · [Algo20](docs/benchmarks/algo20_1214_native_oasp_low_20261214.csv) · [FCS20](docs/benchmarks/fcs20_1214_native_oasp_low_20261214.csv)
  - **`1017-w4a8` Native OASP v2 vs. Matched OpenAI (`20261210`):** [TB2.1 OASP v2](docs/benchmarks/tb21_native_oasp_v2_low_20261210.csv) · [TB2.1 OpenAI](docs/benchmarks/tb21_openai_matched_low_20261209.csv) · [Algo20 OASP v2](docs/benchmarks/algo20_native_oasp_v2_low_20261210.csv) · [Algo20 OpenAI](docs/benchmarks/algo20_openai_matched_low_20261210.csv) · [FCS20 OASP v2](docs/benchmarks/fcs20_native_oasp_v2_low_20261210.csv) · [FCS20 OpenAI](docs/benchmarks/fcs20_openai_matched_low_20261210.csv)
- **ADRs:**
  - [ADR-0001: CANN 9.3 Kernel Fusion, Ascend C AIV Kernels, NEON Engram & NUMA](docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md)
  - [ADR-0002: 100% Byte-Identical Determinism & Deep AIV Fusions](docs/adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md)
  - [ADR-0003: Async CPU–NPU Pipelining, Fast Startup & TBO Roofline](docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md)
  - [ADR-0004: MC2 Verdict, ZeroSync Prefill, mHC/KV AIV Fusions, Adaptive `spec_k` & Sub-30s Startup](docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md)
  - [ADR-0005: Long-Context QSLI Dirty-Workspace Fix, Lossless KV-OOM Preemption & Full-Suite Validation](docs/adr/ADR-0005-long-context-qsli-workspace-and-kv-preemption.md)

---

## Benchmarks (8× Ascend 910B1 Atlas 800T A2, 100% Byte-Identical)

All throughput/latency runs use identical workloads (`~2,956` prompt tokens, `max_tokens=256`, `effort=20`, DSpark MTP + APC enabled on both engines). 8-NPU weight loading completes in **`18.6–23.8 s/card`** (**`26.6–30.0 s` engine ready**, **`38–39 s` full live boot** incl. 40 pre-captured `AclGraph`s).

### `throughput` Mode (`DP2 / TP4 / EP8`, Shared Prefix APC = 94.7%)

| Concurrency | `vLLM-Ascend` Agg | **OminiX DS4F Ascend v6 Agg** | **Speedup** | **User p50** | **TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 43.09 tok/s | **113.11 tok/s** | **2.62×** | 116.16 tok/s | **67.8 ms** |
| **C=4** | 170.61 tok/s | **353.23 tok/s** | **2.07×** | 101.98 tok/s | **176.6 ms** |
| **C=8** | 318.35 tok/s | **597.33 tok/s** | **1.88×** | 93.08 tok/s | **195.3 ms** |
| **C=16** | 587.31 tok/s | **1,005.76 tok/s** | **1.71×** | 77.08 tok/s | **296.1 ms** |
| **C=32** | 1,083.28 tok/s | **1,598.57 tok/s** | **1.48×** | 58.00 tok/s | **412.1 ms** |
| **C=48** | — | **2,114.57 tok/s** | — | 53.36 tok/s | **409.6 ms** |
| **C=64** | 744.04 tok/s | **2,453.42 tok/s** (`2,622.78` warmed) | **3.30×** (`3.53×`) | 46.96 tok/s (`48.16`) | **706.5 ms** |

### `perf` Mode (`DP1 / TP8 / EP8`, Shared Prefix APC = 94.7%)

| Concurrency | `vLLM-Ascend` Agg | **OminiX DS4F Ascend v6 Agg** | **Speedup** | **User p50** | **TTFT p50** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **C=1** | 42.00 tok/s | **138.20 tok/s** | **3.29×** | 142.33 tok/s | **60.7 ms** |
| **C=4** | 164.46 tok/s | **346.29 tok/s** | **2.11×** | 101.63 tok/s | **167.4 ms** |
| **C=8** | 220.25 tok/s | **585.19 tok/s** | **2.66×** | 86.97 tok/s | **219.0 ms** |
| **C=16** | 631.09 tok/s | **1,047.99 tok/s** | **1.66×** | 75.52 tok/s | **320.3 ms** |
| **C=24** | — | **1,301.33 tok/s** | — | 65.97 tok/s | **300.5 ms** |
| **C=32** | 499.11 tok/s | **1,467.96 tok/s** | **2.94×** | 54.72 tok/s | **517.5 ms** |

### Cold Prefix (`APC = 0%`) & Coding Agent Benchmarks (Native OASP vs. OpenAI Chat Completions)

| Workload | Baseline / Comparison | **OminiX DS4F Ascend v6 (Native OASP)** | **Notes / Speedup** |
| :--- | :---: | :---: | :--- |
| **`throughput` Cold `C=1` / `C=8`** | `vLLM-Ascend` 45.27 / 210.46 tok/s | **124.38 (`49.8 ms` TTFT) / 658.15 tok/s** | **2.75× / 3.13×** |
| **`perf` Cold `C=1` / `C=8`** | `vLLM-Ascend` 48.09 / 171.13 tok/s | **126.20 (`59.6 ms` TTFT) / 641.46 tok/s** | **2.62× / 3.75×** |
| **`30.4K`-tok Agents under KV Churn (`tool_wait`, matched `low`)** | `ominix-api` OpenAI HTTP: `5,101.6 ms` TTFT, `5,792 ms` turn, **`0.0%` hit** | **Native OASP + HBM Pin: `118.7 ms` TTFT, `672 ms` turn, `99.43%` hit** | **`42.98×` TTFT · `8.62×` turn · `158.8×` less wire (`2.6 KB`)** |
| **`octos` 2.1.0 `C=16` (`16` real agents, matched `low`)** | `ominix-api` OpenAI HTTP `98.7 s` (`66.0 s` med, `9.72 t/m`, `664.7 t/s`, `88.8%` hit) | **16/16 (`79.5 s`, `51.5 s` med, `12.08 t/m`, `717.5 t/s`, `90.3%` hit)** | **`1.24×` wall · `1.28×` median · `+7.9%` tok/s · `-9%` calls** |
| **`octos` 2.1.0 `C=8` (zero KV pressure, matched `low`)** | `vLLM` OASP `125.1 s` (`246.5 t/s`) · OminiX OpenAI `58.7–66.6 s` (`428–506 t/s`) | **8/8 (`67.6–68.5 s`, `444.7 t/s`, `90.6%` hit / `97.7%` APC)** | **`1.85×` wall vs vLLM OASP · parity vs matched OpenAI (`-89%` wire)** |
| **Terminal-Bench 2.1 (`87` tasks, `N=4`, matched `low`)** | `ominix-api` OpenAI HTTP: `49/87` (`56.32%`, `4h 20m`, `2,321` calls, `3.31M` out, `17` TO) | **Native OASP v2: `53/87` (`60.92%`, `3h 40m`, `2,061` calls, `2.12M` out, `11` TO)** | **`+4.60 pp` (`+4` tasks) · `1.18×` wall (`-40m`) · `-36%` out tok · `0` errors** |
| **AlgoTune `algo20` (`20` tasks, `N=1`, matched `low`)** | `ominix-api` OpenAI HTTP: mean `2.678×` (`2.819×` scored, `13/20` `>=1×`, `5h 16m`, `850` calls) | **Native OASP v2: mean `3.882×` (`20/20` scored, max `39.54×`, `2h 23m`, `479` calls, `97.7%` hit)** | **`+44.9%` mean · `2.22×` wall (`-2h 54m`) · `-44%` calls · `0` errors** |
| **Frontier-CS `fcs20` (`20` tasks, `N=2`, matched `low`)** | `ominix-api` OpenAI HTTP: mean `0.1765` (`0.1961` scored, `8/20` `>0`, `4h 32m`, `22.7M` in) | **Native OASP v2: mean `0.2248` (`0.2367` scored, `12/20` `>0`, `4h 29m`, `38.4M` in, `97.1%` hit)** | **`+27.4%` mean (`+4` nonzero) · `+69%` prompt tokens at `97.1%` hit · `0` errors** |
| **Full 127-Task Matched Suite (`1017-w4a8`, OASP vs OpenAI)** | `ominix-api` OpenAI HTTP: `123/127` scored, `70` nonzero, `14h 08m`, `3,959` calls, `6.62M` out | **Native OASP v2: `126/127` scored, `74` nonzero, `10h 31m`, `3,371` calls, `4.56M` out** | **Higher score on all 3 suites · `1.34×` wall (`-3h 37m`) · `-31%` out tok** |
| **Terminal-Bench 2.1 (`1214` G32 W4A16 vs `1017-w4a8`, OASP)** | `1017-w4a8` (`79.7K` ctx): `53/87` (`60.92%`, `2,061` calls, `2.12M` out, `83.7%` hit) | **`1214` Native G32 (`110.5K`): `61/87` (`70.11%`, `1,654` calls, `1.57M` out, `89.5%` hit)** | **`+9.20 pp` (`14W/6L`) · `-19.7%` calls · `-26.0%` out tok · `0` backend err** |
| **AlgoTune `algo20` (`1214` G32 W4A16 vs `1017-w4a8`, OASP)** | `1017-w4a8`: mean `3.882×` (`9/20` `>=1×`, `6/20` `>1×`, HMean `1.215×`, GMean `1.585×`) | **`1214` Native G32: mean `5.252×` (`18/20` `>=1×`, `14/20` `>1×`, HMean `1.640×`, GMean `2.468×`)** | **`+35.3%` mean · `2.0×` valid · `2.33×` speedup rate (`13W/5L`) · `0` TOs** |
| **Frontier-CS `fcs20` (`1214` G32 W4A16 vs `1017-w4a8`, OASP)** | `1017-w4a8`: mean `0.2248` (`0.2367` scored, `12/20` `>0`, `831` calls, `97.1%` hit) | **`1214` Native G32: mean `0.1502` (`0.1581` scored, `7/20` `>0`, `460` calls, `97.8%` hit)** | **Wins on `151`/`243`/`183`/`5`; `6` Turn-1 `32K` `MaxTokens` + `2` pre-fix `octos` overflows** |

Full 127-task `1214` vs. `1017-w4a8` and OASP vs. OpenAI per-task tables, KV-pressure & `octos C=1..16` raw JSONs ([octos_ab/](docs/benchmarks/octos_ab/)), and continuous NPU telemetry (**`99.30%` APC hit rate**, **`3.776 tok/step` DSpark accept** across `12h 57m` on `1214`; **`99.26%` APC** across `20h 19m` on `1017-w4a8`; `0` errors / `0` leaked pins): [docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md). Reproduce with [scripts/bench_oasp_kv_pressure.py](scripts/bench_oasp_kv_pressure.py) and [scripts/bench_octos.py](scripts/bench_octos.py).

---

## Custom Ascend C (`dav-c220-vec`) AIV & ARM64 NEON Kernels

All **19 standalone Ascend C (`dav-c220-vec`) AIV kernels** (**18 active in production** + 1 retained bit-exact Cube-vs-AIV study kernel) live in [deepseek-v41-ascend/kernels/dsv41_aiv_kernels.cpp](deepseek-v41-ascend/kernels/dsv41_aiv_kernels.cpp), compile at `cargo build` time via `ccec` + `ld.lld` ([build.rs](deepseek-v41-ascend/build.rs)), and run inside `AclGraph` via `aclrtLaunchKernelWithHostArgs` with zero ACLNN workspace allocations (~1,300+ kernel launches eliminated per step). Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §4.2 and [ADR-0001](docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md)–[ADR-0004](docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md).

| # | Kernel | Scope / Fused Ops (Launches) | Hardware Parity | Speedup (910B1) | Status |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | `dsv41_fused_router` | Target `AllToAllV` prefill (`t_ep > 2048`) top-6 router (`400 -> 40`) | `id_mis=0`, `cos=1.0` | **`16.61×`** | Active |
| 2 | `dsv41_fused_router_pack_ep8_i8` | Target ZeroSync EP8 pre-AllGather router + 64B I8 pack (`440 -> 40`) | **100% bit-exact** | **`7.38×`** (#2+#3) | Active |
| 3 | `dsv41_fused_unpack_mask_i8` | Target ZeroSync EP8 post-AllGather unpack + local mask (`400 -> 40`) | **100% bit-exact** | *(with #2)* | Active |
| 4 | `dsv41_fused_router_pack_ep8_bf16` | DSpark ZeroSync EP8 pre-AllGather `E=128, K=3` + BF16 pack (`33 -> 3`) | **100% bit-exact** | Verified | Active |
| 5 | `dsv41_fused_unpack_mask_bf16` | DSpark ZeroSync EP8 post-AllGather unpack + local mask (`24 -> 3`) | **100% bit-exact** | Verified | Active |
| 6 | `dsv41_fused_rms_norm_bf16_i8` | Single-pass UB FFN RMSNorm emitting `y_bf16` + `(y_i8, y_sc)` (`80 -> 40`) | `max=0`, `max_sc_d=0.0` | **`2.42×`** | Active |
| 7 | `dsv41_fused_engram_gate` | Engram layers `1, 14` (replaces 950-only `aclnnEngramGate`, `62 -> 2`) | `cos=1.0`, `max_abs=0.0` | **`6.90×`** | Active |
| 8 | `dsv41_fused_mhc_collapse` | Eager / standalone 4-stream mHC delayed collapse (`4 -> 1`) | `cos=1.0`, `max_abs=0.0` | **`3.40×–3.64×`** | Active |
| 9 | `dsv41_fused_clipped_swiglu_quant_i8` | 40L W8A8 shared experts `clipped_swiglu(10.0) + quant(I8)` (`80 -> 40`) | **`0 / 110,592` diffs** | **`3.25×`** (`1.96×` vs CANN) | Active |
| 10 | `dsv41_fused_qli_prep` | 8L QLI RoPE + `WholeReduceMax` I8 quant + `iw` + `pad64` (`80–112 -> 8`) | `sc=0`, `iw=0`, `max_iq=1` | **`5.29×`** | Active |
| 11 | `dsv41_fused_c2_pool_norm` | C2 layers `2, 8, 14` carry + exact IEEE `sigmoid` pool + norm (`42 -> 3`) | **`0 / 24,576` diffs** | **`8.59×`** | Active |
| 12 | `dsv41_fused_cast_f32_argmax` | Target LM-head `BF16 -> F32` cast + local Top-1 argmax (`2 -> 1`) | **`exact=true`** | **`7.15×`** | Active |
| 13 | `dsv41_fused_markov_local_argmax` | DSpark 5-step Markov argmax (`30 -> 5`, zero `[B, V]` F32 HBM) | **`exact=true`** | **`7.63×`** | Active |
| 14 | `dsv41_fused_engram_gate_quarot` | `cast + QuaRot[32×32] + engram_gate` study ([ADR-0003](docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md), `33 -> 1`) | **`0 / 983,040` diffs** | `0.29×` vs AIC Cube | Retained *(Cube faster)* |
| 15 | `dsv41_fused_kv_norm_rope_scatter` | Target (`40L`) + DSpark (`3L`) `RMSNorm + RoPE + paged scatter` (`120 -> 40`) | **`0` bit diffs** | **`5.85×–12.24×`** | Active |
| 16 | `dsv41_fused_mhc_collapse_norm` | Boundary `mhc_collapse + RMSNorm` (L0, post-Engram L1/L14, DSpark) | **100% bit-exact** | Boundary fusion | Active |
| 17 | `dsv41_fused_mhc_post_collapse_norm` | `mhc_post + collapse(next_pre) + RMSNorm (+ I8)` (hides 80× `mhc_pre`) | **`0/0/0` diffs** | **`3.30×–5.65×`** | Active |
| 18 | `dsv41_fused_router_pack_ep8_bf16_384` | `1214` W4A16 Target ZeroSync EP8 pre-AllGather `E=384, K=6` + BF16 pack (`440 -> 40`) | **100% bit-exact** | ZeroSync EP8 | Active (`1214`) |
| 19 | `dsv41_fused_unpack_mask_bf16_384` | `1214` W4A16 Target ZeroSync EP8 post-AllGather BF16 unpack + local mask (`400 -> 40`) | **100% bit-exact** | ZeroSync EP8 | Active (`1214`) |
| *CPU* | `dequant_engram_row_256` | Kunpeng-920 192-core 16-lane ARM64 NEON INT8/FP8+E8M0 → BF16 ([engram.rs](deepseek-v41-ascend/src/engram.rs)) | **100% bit-exact** | Zero-stall `188.84 GiB` | Active |

---

## Reproducible End-to-End Setup & Verification

### Prerequisites
- **Hardware:** 8× Huawei Ascend 910B1 (64 GiB HBM each, Atlas 800T A2, `aarch64` Linux) with `>= 512 GiB` host RAM (for CPU-offloaded Engram tables).
- **Software:** Huawei CANN `9.3.0` (`ccec` + `ld.lld` + `libascendcl.so` + `libhccl.so` + `libopapi_transformer.so`), `g++` (for C++ stdlib headers used by `ccec`), Rust `1.85+` (`cargo`).
- **Weights:** Official `DeepSeek-V4.1-Flash-1214` (`FP8_E4M3` + `MXFP4` + `F8_E8M0`, loaded directly with zero conversion) or `DeepSeek-V4.1-Flash-1017-w4a8` safetensors directory (`DSV41_MODEL_DIR`).

### 1. Clone, Build & Run Unit Tests
```bash
git clone https://github.com/OminiX-ai/OminiX-ds4f-ascend.git
cd OminiX-ds4f-ascend

# Point to your CANN 9.3 installation (auto-detects /usr/local/Ascend/ascend-toolkit/latest if installed there)
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export ASCEND_OPP_PATH="${ASCEND_HOME_PATH}/opp"
export ASCEND_AICPU_PATH="${ASCEND_HOME_PATH}"

# Compiles the 16 Ascend C dav-c220-vec AIV kernels via ccec + all pure-Rust binaries
cargo test  --release --lib
cargo build --release --bins
```

### 2. Verify 100% Byte-Identical Parity & DSpark Speculative Equivalence
Reference golden logprobs are bundled in [deepseek-v41-ascend/assets/golden_vllm_ref.json](deepseek-v41-ascend/assets/golden_vllm_ref.json):
```bash
export DSV41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-w4a8
export HCCL_DETERMINISTIC=true

./target/release/dsv41-parity-check "$DSV41_MODEL_DIR" throughput --byte-exact
# Expected: det(R1==R2)=6/6 | spec(K5==K0)=6/6 | avg_K5_tps ~189 tok/s
```

### 3. Start & Switch Modes
[scripts/ominix-ascend-ctl.sh](scripts/ominix-ascend-ctl.sh) auto-detects the built binary, CANN toolkit path, and host primary NIC/IP (`HCCL_IF_IP` / `HCCL_SOCKET_IFNAME`):
```bash
export DSV41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017-w4a8

./scripts/ominix-ascend-ctl.sh start throughput   # DP2 / TP4 / EP8 (default)
./scripts/ominix-ascend-ctl.sh status
./scripts/ominix-ascend-ctl.sh switch perf        # DP1 / TP8 / EP8 (lowest C=1 latency)
```

Verify inference & throughput benchmark:
```bash
curl -fsS http://127.0.0.1:8000/health
./target/release/dsv41-bench \
  --url http://127.0.0.1:8000 --model dsv41 --max-tokens 256 \
  --shared --effort 20 --concurrencies 1,4,8,16,32,64
```

### 4. Run Behind `OminiX-API` (OpenAI HTTP, Responses API, OASP WS/UDS)
Build `ominix-api` from [OminiX-API](https://github.com/OminiX-ai/OminiX-API) (`main`):
```bash
git clone https://github.com/OminiX-ai/OminiX-API.git
cd OminiX-API
cargo build --release --manifest-path ascend-vllm/Cargo.toml
```
Launch with ready-to-use profiles in [config/](config/):
- **Single-backend (`OminiX-ds4f-ascend` only):**
  ```bash
  source /path/to/OminiX-ds4f-ascend/config/ominix-api-ascend.env
  ./ascend-vllm/target/release/ominix-api
  curl -fsS http://127.0.0.1:8088/readyz
  ```
- **Dual-backend (`OminiX-ds4f-ascend` + `OminiX-ds4f-cluster` Apple Silicon MLX):**
  ```bash
  export OMINIX_RESPONSES_UPSTREAM_URL="http://<mac-coordinator-ip>:8013"
  source /path/to/OminiX-ds4f-ascend/config/ominix-api-dual.env
  ./ascend-vllm/target/release/ominix-api
  ```
  Routes `"model": "dsv41-ascend"` to Ascend 8×910B1 and `"model": "dsv41-mlx"` to Apple Silicon MLX over the same `:8088` gateway and `~/.ominix/oasp.sock`.

### 5. Reproduce the 3-Stage Coding Agent Benchmark Suite (TB2.1 + Algo20 + FCS20)
From a Harbor + Docker evaluation host with `octos` built and `OASP_BASE_URL` pointing to `ominix-api :8088`:
```bash
OASP_BASE_URL=http://<ascend-host>:8088 \
OCTOS_LINUX_BIN=/path/to/octos \
HARBOR_DIR=/path/to/harbor-workspace \
EFFORT=low \
  ./scripts/bench-agent-suite.sh
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
