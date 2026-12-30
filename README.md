# Hy4.1-flash (FITQ 2.0 2.5 bpw `fq2p5`, `dense4bpw`) on 1x and 2x NVIDIA DGX Spark (CUDA SM12.1 + DFly2.1)

- **1x DGX Spark Live Dossier (`20261230-004150-logic`):** [recipes.c21r.com](https://recipes.c21r.com/target/hy41-flash-fitq2-2p5bpw-dense4bpw-1x-dgx-spark/20261230-004150-logic/) | [Logic Gate](https://recipes.c21r.com/logic/hy41-flash-fitq2-2p5bpw-dense4bpw-1x-dgx-spark/)
- **2x DGX Spark RoCE Live Dossier (`20261230-012547-logic`):** [recipes.c21r.com](https://recipes.c21r.com/target/hy41-flash-fitq2-2p5bpw-dense4bpw-2x-dgx-spark-roce/20261230-012547-logic/) | [Logic Gate](https://recipes.c21r.com/logic/hy41-flash-fitq2-2p5bpw-dense4bpw-2x-dgx-spark-roce/)
- **Universal Weights (`86.76 GiB`):** [`BobClawblaw/Hy4.1-flash-FITQ2-2.5bpw-dense4bpw`](https://huggingface.co/BobClawblaw/Hy4.1-flash-FITQ2-2.5bpw-dense4bpw) @ `76dcb64604b2f0fcf7919ae0c0bf37593dfb931d`
- **Engine:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/hy41-quant-3bpw-dense6bpw) @ `6da6599eee` (CUDA SM12.1 + native DFly2.1 `fuse012` + logit-correction drafter + resident 4-bit Engram)
- **Official Lossless BF16 Baseline:** [4x DGX Spark TP=4 RoCE + DFly2.1 (`20261230-095049-logic`)](https://recipes.c21r.com/target/hy41-flash-bf16-4x-dgx-spark-roce/20261230-095049-logic/) | [PR #12519](https://github.com/ashhart/TensorFold/pull/12519) | [PR #12520](https://github.com/ashhart/TensorFold/pull/12520) | [PR #12521](https://github.com/ashhart/TensorFold/pull/12521) | [PR #12645](https://github.com/ashhart/TensorFold/pull/12645) | [PR #12647](https://github.com/ashhart/TensorFold/pull/12647)
- **Sibling Recipes:** [1x M5 Ultra 256 GB (FITQ 2.0)](https://github.com/cantkow/hy41-flash-fitq2-2p5bpw-m5-ultra) | [1x / 2x DGX Spark (EXL3 2.5 bpw)](https://github.com/cantkow/hy41-flash-exl3-2p5bpw-dgx-spark)

## Verified Qualification (`recipe-harness`, 1x and 2x DGX Spark)

| Metric | FITQ 2.0 2.5 bpw (1x DGX Spark 128 GB, TP=1) | FITQ 2.0 2.5 bpw (2x DGX Spark RoCE, TP=2) | EXL3 2.5 bpw (2x DGX Spark RoCE, TP=2) | Official Lossless BF16 (4x DGX Spark RoCE) |
|---|---|---|---|---|
| **Memory & Context** | `59.52 GiB` model + `36.88 GiB` resident Engram (`15 GiB` avail, `0` swap), `131,072` ctx | `33.13 GiB` model + `18.44 GiB` resident Engram / rank (`56-58 GiB` avail/node), `131,072` ctx | `34.51 GiB` model + `18.44 GiB` Engram / rank, `131,072` ctx | 4x TP=4 RoCE, `131,072` ctx |
| **Speculative Decode (DFly2.1)** | **31.7 tok/s** (`1.48x` vs `21.4` plain; `39.4` code, `32.5` struct; `4/4` EXACT, `2.30` tok/rnd) | **50.0 tok/s** (`1.54x` vs `32.4` plain; **62.9** code, `52.5` struct; `4/4` EXACT, `2.34` tok/rnd) | `48.8 tok/s` (`1.53x` vs `31.9` plain; `60.2` code, `52.4` struct; `4/4` EXACT) | `24.1 tok/s` (`1.21x` vs `19.9` plain; `27.2` code, `4/4` EXACT; `30.4/30.6` logic) |
| **Cold Prefill (`4.7K / 18.6K / 37.2K`)** | `208.7 / 206.5 / 208.0 tok/s` | `351.8 / 357.6 / 328.4 tok/s` | **1,233.4 / 1,231.2 / 943.7 tok/s** | `246.7 / 1,467.5 / 2,007.1 tok/s` |
| **Logic Gate (Off / On)** | **10/10** / **10/10** (`0` leaks) | **10/10** / **10/10** (`0` leaks) | **10/10** / **10/10** (`0` leaks) | `10/10` / `10/10` (`0` leaks) |
| **MMLU-57 / GSM8K-50 (Off)** | **50/57 (87.7%)** @ `25.9` / **50/50** @ `36.1 tok/s` | **50/57 (87.7%)** @ `37.9` / **50/50** @ `47.0 tok/s` | `48/57 (84.2%)` @ `45.0` / `50/50` @ `64.7 tok/s` | `50/57 (87.7%)` / `50/50 (100.0%)` |
| **Built-in Vision (`SigLIP2 ViT`)** | **6/6 (100.0%)** (`23.6 tok/s`, `13.1s`) | **6/6 (100.0%)** (`19.2 tok/s`, `15.4s`) | `6/6 (100.0%)` (`45.3 tok/s`) | `6/6` (`20.8 tok/s`) |
| **Hermes Multi-Turn Agentic** | **PASS (`496.9s`)** (`4/4` modules, `0` repeats) | **PASS (`358.7s`)** (`4/4` modules, `0` repeats) | **PASS (`130.6s`)** (`4/4` modules, `0` repeats) | PASS (`92.8s`) |
| **Structured / Tools** | **18/18** (`12/12` parity) / **5/5** | **18/18** (`12/12` parity) / **5/5** | `18/18` (`12/12` parity) / `5/5` | `18/18` (`12/12` parity) / `5/5` |

> Note: On NVIDIA DGX Spark, FITQ 2.0 `fq2p5` leads MMLU/logic accuracy (`50/57` MMLU, `10/10` logic off+on on both 1x and 2x Spark) and speculative decode (`50.0 tok/s` on 2x Spark, `31.7 tok/s` on 1x Spark). If your workload is prefill-heavy or agentic-turn latency sensitive, see [`hy41-flash-exl3-2p5bpw-dgx-spark`](https://github.com/cantkow/hy41-flash-exl3-2p5bpw-dgx-spark) for EXL3's SM12.1 MMA prefill kernel (`1,233 tok/s` on 2x Spark, `812 tok/s` on 1x Spark).

## Quick Start

### Step 1: Download Weights & Build TensorFold (CUDA SM12.1)

```bash
hf download BobClawblaw/Hy4.1-flash-FITQ2-2.5bpw-dense4bpw \
  --revision 76dcb64604b2f0fcf7919ae0c0bf37593dfb931d \
  --local-dir ~/models/Hy4.1-flash-FITQ2-2.5bpw-dense4bpw

git clone --branch feat/hy41-quant-3bpw-dense6bpw --single-branch https://github.com/cantkow/TensorFold.git ~/TensorFold
cd ~/TensorFold && git checkout 6da6599eee
zig build native -Dnvcc="$(command -v nvcc)" -Dsm=121 -Doptimize=ReleaseFast
mkdir -p ~/bin && cp zig-out/native/bin/tensorfold-native ~/bin/tensorfold-native

git clone https://github.com/cantkow/hy41-flash-fitq2-2p5bpw-dgx-spark.git
cd hy41-flash-fitq2-2p5bpw-dgx-spark
```

### Option A: Single DGX Spark (128 GB, TP=1, Resident 4-Bit Engram + DFly2.1)

```bash
TENSORFOLD_API_KEY="apikey" ./serve_1xspark.sh up 8888
```

### Option B: Dual DGX Spark (2x 128 GB, TP=2 Dual-Rail 200 GbE RoCE + DFly2.1)

Stage the binary and weights on Rank 1, then run from Rank 0:

```bash
scp ~/bin/tensorfold-native <rank1-ssh>:~/bin/tensorfold-native
MASTER_IP=<rank0-roce-ip> WORKER_SSH=<rank1-ssh> TENSORFOLD_API_KEY="apikey" ./serve_2xspark.sh up 8888
```

## License

Recipe scripts and documentation are MIT licensed. Derived model weights follow the **Tencent Hy License, Version 1.0** from [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash).
