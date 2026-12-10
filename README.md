# OminiX DS4F Ascend

Pure-Rust + standalone Ascend C (`dav-c220-vec`) inference engine for **DeepSeek-V4.1-Flash** (`492.49 GiB` W4A8/W8A8/BF16 + `188.84 GiB` CPU-offloaded INT8+E8M0 Engram) on **8× Huawei Ascend 910B1** (Atlas 800T A2, CANN `9.3.0`) — **zero Python, zero PyTorch, zero Triton, zero Docker**, with **100% byte-identical deterministic inference** by default (`HCCL_DETERMINISTIC=true`, `DSpark MTP K=5 == K=0`, cross-topology `APC cold == warm`).

The Ascend counterpart to [OminiX-ds4f-cluster](https://github.com/OminiX-ai/OminiX-ds4f-cluster) (Apple Silicon MLX/Metal).

- **Crate guide:** [deepseek-v41-ascend/README.md](deepseek-v41-ascend/README.md)
- **Architecture guide:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Full 3-Stage Agent Benchmark Reference & Raw CSVs:** [docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md) ([TB2.1 OASP](docs/benchmarks/tb21_native_oasp_low_20261209.csv) · [TB2.1 OpenAI](docs/benchmarks/tb21_openai_matched_low_20261209.csv) · [TB2.1 Dec 7](docs/benchmarks/tb21_low_20261207.csv) · [Algo20](docs/benchmarks/algo20_low_20261207.csv) · [FCS20](docs/benchmarks/fcs20_low_20261207.csv))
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
| **Terminal-Bench 2.1 (`87` tasks, `N=4`, matched `low`)** | `ominix-api` OpenAI HTTP: `49/87` (`56.3%`, `4h 20m`, `335.7 s` med, `17` timeouts; clean 80: `47/80` `58.8%`) | **Native OASP: `51/87` (`58.6%`, `3h 24m`, `181.0 s` med, `9` timeouts; clean 80: `51/80` `63.8%`)** | **`+5.0 pp` clean pass · `1.63×` clean med (`1.28×` raw wall) · `-31%` out tok · `0` errors** |
| **AlgoTune `algo20` (`20` tasks, `N=1`, `low`, OASP)** | — | **Mean `2.658x`** (clipped HMean **`1.229x`**, GMean **`1.552x`**, max **`21.57x`**), `6h 26m` | 0 backend errors |
| **Frontier-CS `fcs20` (`20` tasks, `N=2`, `low`, OASP)** | — | **Mean `0.2333` (`23.33/100`)**, `11/20` non-zero (max `0.603`), `4h 18m` | 0 backend errors |

Full native OASP KV-pressure & `octos C=8` tables, raw JSONs ([octos_ab/](docs/benchmarks/octos_ab/)), and 127-trial full-suite telemetry (`15h 15m`, `18.69M` computed tokens, `98.97%` APC hit rate, `3.423 tok/step` DSpark accept, `14` lossless KV preemptions, `0` errors): [docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md](docs/benchmarks/AGENT_FULL_SUITE_RESULTS.md). Reproduce with [scripts/bench_oasp_kv_pressure.py](scripts/bench_oasp_kv_pressure.py) and [scripts/bench_octos.py](scripts/bench_octos.py).

---

## Reproducible End-to-End Setup & Verification

### Prerequisites
- **Hardware:** 8× Huawei Ascend 910B1 (64 GiB HBM each, Atlas 800T A2, `aarch64` Linux) with `>= 512 GiB` host RAM (for CPU-offloaded Engram tables).
- **Software:** Huawei CANN `9.3.0` (`ccec` + `ld.lld` + `libascendcl.so` + `libhccl.so` + `libopapi_transformer.so`), `g++` (for C++ stdlib headers used by `ccec`), Rust `1.85+` (`cargo`).
- **Weights:** `DeepSeek-V4.1-Flash-1017-w4a8` safetensors directory (`DSV41_MODEL_DIR`).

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
