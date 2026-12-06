# OminiX DS4F Ascend

Pure-Rust + standalone Ascend C (`dav-c220-vec`) inference engine for **DeepSeek-V4.1-Flash** (`492.49 GiB` W4A8/W8A8/BF16 + `188.84 GiB` CPU-offloaded INT8+E8M0 Engram) on **8× Huawei Ascend 910B1** (Atlas 800T A2, CANN `9.3.0`) — **zero Python, zero PyTorch, zero Triton, zero Docker**, with **100% byte-identical deterministic inference** by default (`HCCL_DETERMINISTIC=true`, `DSpark MTP K=5 == K=0`, cross-topology `APC cold == warm`).

The Ascend counterpart to `OminiX-ds4f-cluster` (Apple Silicon MLX/Metal).

- **Crate guide:** [deepseek-v41-ascend/README.md](deepseek-v41-ascend/README.md)
- **Architecture guide:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **ADRs:**
  - [ADR-0001: CANN 9.3 Kernel Fusion, Ascend C AIV Kernels, NEON Engram & NUMA](docs/adr/ADR-0001-cann93-kernel-fusion-and-ascendc-kernels.md)
  - [ADR-0002: 100% Byte-Identical Determinism & Deep AIV Fusions](docs/adr/ADR-0002-byte-identical-determinism-and-deep-aiv-fusions.md)
  - [ADR-0003: Async CPU–NPU Pipelining, Fast Startup & TBO Roofline](docs/adr/ADR-0003-tbo-async-pipeline-and-fast-startup.md)
  - [ADR-0004: MC2 Verdict, ZeroSync Prefill, mHC/KV AIV Fusions, Adaptive `spec_k` & Sub-30s Startup](docs/adr/ADR-0004-zero-sync-prefill-mhc-kv-aiv-and-fast-startup.md)

---

## Benchmarks (8× Ascend 910B1 Atlas 800T A2, 100% Byte-Identical)

All throughput/latency runs use identical workloads (`~2,956` prompt tokens, `max_tokens=256`, `effort=20`, DSpark MTP + APC enabled on both engines). 8-NPU weight loading completes in **`18.6–23.8 s/card`** (**`26.6–30.0 s` engine ready**, **`39 s` full live boot** incl. 40 pre-captured `AclGraph`s).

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

### Cold Prefix (`APC = 0%`) & Live `octos` Coding Agent (`C=8`, OASP)

| Workload | `vLLM-Ascend` | **OminiX DS4F Ascend v6** | **Speedup** |
| :--- | :---: | :---: | :---: |
| **`throughput` Cold `C=1` / `C=8`** | 45.27 / 210.46 tok/s | **124.38 (`49.8 ms` TTFT) / 658.15 tok/s** | **2.75× / 3.13×** |
| **`perf` Cold `C=1` / `C=8`** | 48.09 / 171.13 tok/s | **126.20 (`59.6 ms` TTFT) / 641.46 tok/s** | **2.62× / 3.75×** |
| **Live `octos` 2.1.0 `C=8` (8 tasks)** | 8/8 (`125.1 s`, `65.5 s` med, `246.5 t/s`) | **8/8 (`75.8 s`, `47.31 s` med, `418.1 t/s`)** | **1.70× tok/s** |

---

## Quickstart

### 1. Build
```bash
export ASCEND_HOME_PATH=/data/cann/cann-9.3.0.P257
export ASCEND_OPP_PATH=${ASCEND_HOME_PATH}/opp
export ASCEND_AICPU_PATH=${ASCEND_HOME_PATH}

cargo build --release --bins
```

### 2. Start & Switch Modes
```bash
# throughput (DP2/TP4/EP8) or perf (DP1/TP8/EP8)
./scripts/ominix-ascend-ctl.sh start throughput
./scripts/ominix-ascend-ctl.sh switch perf
./scripts/ominix-ascend-ctl.sh status
```

### 3. Run Behind `OminiX-API` (OpenAI HTTP, Responses API, OASP WS/UDS)
Ready-to-use environment profiles live in [config/](config/):
- **Single-backend (`OminiX-ds4f-ascend` only)**:
  ```bash
  source config/ominix-api-ascend.env
  ominix-api
  ```
- **Dual-backend (`OminiX-ds4f-ascend` + `OminiX-ds4f-cluster` Apple Silicon MLX)**:
  ```bash
  source config/ominix-api-dual.env
  ominix-api
  ```
  Routes `"model": "dsv41-ascend"` to Ascend 8×910B1 and `"model": "dsv41-mlx"` to Apple Silicon MLX over the same `:8088` gateway and `~/.ominix/oasp.sock`.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
