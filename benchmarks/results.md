# Benchmark results

All measurements on one machine: RTX 3060 12 GB (sm_86), 8-vCPU KVM guest on Zen 4, 15 GB DDR5
(57.9 GB/s measured sequential read), Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS with a 38.15 GiB BF16 PLE
table, `KV q4_0`, custom `llama.cpp` `88a9a4c` (`sm86-znver4`).

Method: each configuration is a fresh `llama-server` process; decode is the server-reported `tg`
over **160 generated tokens**, 6 samples per arm after one warm-up, prompt = 255 tokens; the
prompt-echo `pp` is prefill on a ~4.1k-token prompt. `temp 1.0` arms use
`top-p 0.95 / top-k 20 / min-p 0`. VRAM is sampled with NVML and the "free" column is the
**minimum** observed across greedy, sampling and prefill phases. `load` is seconds to a healthy
`/health` endpoint. Rows marked **OOM** died during load (`container died during load`).

Common flags in every arm:

```
--ple …-ngram-BF16.gguf --mmproj …-BF16.gguf --no-mmproj-offload
-ot per_layer_token_embd=CPU -lm mmap -lzm on --cache-ram 0
-ngl 99 --n-cpu-moe 40 -fa on --jinja -np 1 -ctk q4_0 -ctv q4_0 -b 2048 -t 7
```

---

## 1. Reference point: the original 1M baseline

| Config | `-c` | `-ub` | op-offload | MoE cache | MTP | decode greedy | decode `temp 1.0` |
|---|---|---|---|---|---|---|---|
| original 1M baseline (static `-ot`, no cache) | 1048576 | 128 | on | none | no | 30.2 tok/s | 27.7 tok/s |

This is the recipe the three profiles are measured against. Effective DRAM traffic during decode
was 10.2 GB/s of a 57.9 GB/s budget (17.6 %), CPU at 92 % on 7 threads, GPU ~70 % idle,
PCIe Gen4 x16 verified under load, disk 0.14–1.2 MiB/s steady state. Decode was latency-bound on
a CPU-issued host-resident expert gather, not bandwidth- or compute-bound.

---

## 2. 1M sweep (`-c 1048576`)

The 1M profile is the most constrained: the `q4_0` KV cache alone is **9448 MiB** (measured
9448 bytes/token), leaving ~2.3 GiB for weights, compute buffers and the expert cache.

| Config | `-ub` | op-offload | MoE cache | MTP | decode greedy | decode `temp 1.0` | prefill | VRAM used / free | load |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 128 | on | none | no | 30.2 | 27.7 | — | — | — |
| MTP attempt (`-ctkd/-ctvd q4_0`, `n-max 1`) | 128 | on | 448 | yes | **OOM** | — | — | — | — |
| **final** (`-ub 16 --no-op-offload`) | 16 | off | **448** | no | **39.9** | **35.1** | 53 @ 4k / 77.5 @ 15.4k | 12232 / **56** | ~36–42 s |
| final, live through `llama-swap` | 16 | off | 448 | no | 34.9 | 33.0 | — | 12236 / **52** | 37.0 s |

Final-profile detail, greedy arm (`temp 0`, 160 tokens per run):

| run | decode (tok/s) | `pp` (tok/s) | wall (s) |
|---|---|---|---|
| warm 1 | 39.84 | 33.70 | 4.43 |
| warm 2 | 40.03 | 33.09 | 4.16 |
| warm 3 | 40.09 | 36.31 | 4.15 |
| **average** | **39.98** | — | — |

Live `llama-swap` arm, 6 samples (first sample is the post-swap cold outlier):

| | samples (tok/s) | median | min | max |
|---|---|---|---|---|
| greedy | 24.36, 34.79, 35.06, 35.24, 34.74, 35.07 | **34.93** | 24.36 | 35.24 |
| `temp 1.0` | 30.38, 29.33, 33.13, 33.21, 32.76, 33.45 | **32.95** | 29.33 | 33.45 |

Notes:
* MTP at 1M needs ~2 GiB that does not exist: it OOMs during load regardless of cache size.
  This is the binding constraint on the whole 1M profile.
* `-ub 128 --op-offload` at 1M cannot coexist with a useful MoE cache. `-ub 16 --no-op-offload`
  frees ~268 MiB, which is spent on the 448 MiB cache instead of prefill throughput — a good
  trade for a long-context workload, a bad one for RAG-style bulk ingestion.
* VRAM headroom options, derived from the measured curve rather than tested here:
  `--moe-cache-mib 384` → ~222 MiB free; `-ub 32 --moe-cache-mib 320` → ~200 MiB free with
  better 4k prefill than `-ub 16`.

---

## 3. Uncached 15.4k stress test at 1M

Purpose: prove the 52–56 MiB VRAM margin survives a prompt that is *not* in the prefix cache,
i.e. no reuse of previously computed KV blocks.

| Metric | Value |
|---|---|
| prompt tokens | 15426 |
| `cache_prompt` | `false` (uncached) |
| prefill `pp` | **77.49 tok/s** |
| decode `tg` | 23.94 tok/s |
| total wall | 199.8 s |
| VRAM peak / min free | 12232 MiB / **56 MiB** |
| completion | `finish: length`, coherent output |

The margin held. Trying the same with `--moe-cache-mib 512` or `-ub 32` at 1M is where loads start
dying instead of requests failing, so the 448 MiB figure is the practical ceiling on a 12 GB card
that also runs a desktop.

---

## 4. 512k sweep (`-c 524288`)

Progression: no cache → static/tuned cache → threads → ubatch → op-offload → MTP.

| Config | `-ub` | `-t` | op-offload | MoE cache | greedy | `temp 1.0` | prefill 4k | TTFT (s) | VRAM free |
|---|---|---|---|---|---|---|---|---|---|
| baseline, no cache | 64 | 7 | off | — | 24.9 | — | 84.0 | 48.6 | 5150 |
| cache 3000 | 64 | 7 | off | 3000 | 58.6 | — | 85.0 | 48.6 | 2150 |
| cache 4000 | 64 | 7 | off | 4000 | 64.5 | — | 85.9 | 48.0 | 1152 |
| cache 4800 | 64 | 7 | off | 4800 | 67.3 | — | 84.0 | 49.2 | 352 |
| cache 5000 | 64 | 7 | off | 5000 | 68.2 | — | 89.3 | 46.2 | 154 |
| cache 5200 | 64 | 7 | off | 5200 | **OOM** | — | — | — | — |
| cache 4800, 6 threads | 64 | 6 | off | 4800 | 64.8 | — | — | — | 352 |
| cache 4800, 8 threads | 64 | 8 | off | 4800 | 66.7 | — | — | — | 352 |
| cache 4800, ub 128 | 128 | 7 | off | 4800 | 66.7 | — | 114.5 | 36.0 | 134 |
| cache 4800, op-offload | 64 | 7 | on | 4800 | 65.5 | — | **183.0** | **22.6** | 348 |
| cache 5000, op-offload | 64 | 7 | on | 5000 | 67.2 | — | 136.7 | 30.2 | 150 |
| cache 4800, ub 128, op-offload | 128 | 7 | on | 4800 | 66.6 | 56.3 | 240.3 | 17.2 | 132 |
| cache 4400, ub 128, op-offload | 128 | 7 | on | 4400 | 64.7 | 53.0 | 235.3 | 17.5 | 530 |
| cache 3600, ub 256, op-offload | 256 | 7 | on | 3600 | 61.7 | — | 248.0 | 16.6 | 1036 |
| hybrid `-ot` cheap-3, cache 3600 | 64 | 7 | on | 3600 | 63.4 | — | 188.6 | 21.9 | 894 |
| **cache 4600, ub 128, op-offload** | **128** | **7** | **on** | **4600** | **67.0** | **56.2** | **246.1** | **16.8** | **338** |
| cache 4600, ub 128, op-offload (rerun) | 128 | 7 | on | 4600 | 65.1 | 50.3 | 255.0 | 16.2 | 338 |
| cache 4600, ub 128, op-offload, 8 threads | 128 | 8 | on | 4600 | 65.8 | — | — | — | 338 |
| cache 4400, ub 256, op-offload | 256 | 7 | on | 4400 | 65.2 | — | 285.6 | 14.5 | 232 |
| MTP `n-max 1`, cache 2800 | 64 | 7 | off | 2800 | 67.2 (84.9 % acc) | — | 78.1 | 52.8 | 350 |
| MTP `n-max 1`, cache 3000 | 64 | 7 | off | 3000 | 68.1 (84.9 % acc) | — | 78.6 | 52.5 | 154 |
| MTP `n-max 2`, cache 2800 | 64 | 7 | off | 2800 | 65.5 (68.7 % acc) | — | 78.3 | 52.7 | 348 |
| MTP `n-max 1`, cache 2800, op-offload | 64 | 7 | on | 2800 | 67.2 (82.8 % acc) | 56.1 | 149.7 | 27.6 | 346 |
| MTP `n-max 1`, cache 3000, op-offload | 64 | 7 | on | 3000 | 67.4 (82.8 % acc) | — | 170.2 | 24.3 | 150 |
| MTP `n-max 2`, cache 3000, op-offload | 64 | 7 | on | 3000 | 70.4 (71.0 % acc) | — | 166.2 | 24.8 | 148 |
| MTP `n-max 2`, cache 2800, op-offload | 64 | 7 | on | 2800 | 66.5 (71.0 % acc) | 47.4 | 156.0 | 26.5 | 344 |
| MTP `n-max 1`, cache 2200, op-offload, ub 128 | 128 | 7 | on | 2200 | 60.2 (82.8 % acc) | — | 185.4 | 22.3 | 524 |
| MTP `n-max 1`/`2`, cache 4400 / 3800 / 3400 | 64 | 7 | off | — | **OOM** | — | — | — | — |

Reading the sweep:

* **Cache is the whole game.** 24.9 → 67.3 tok/s from 0 → 4800 MiB; the last 200 MiB (4800 → 5000)
  are still worth +0.9 tok/s, and 5200 MiB kills the load. 4600–4800 with 300–350 MiB free is the
  safe plateau; 5000 works but only if the desktop is not using the GPU.
* **7 threads is the optimum** (6 → 64.8, 7 → 67.3, 8 → 66.7): 8 vCPUs minus one for the driver and
  the PLE page-fault path.
* **`--op-offload` is a free 2.9× on prefill** (84 → 246 tok/s at `-ub 128`) for ~0.3 tok/s of
  decode and 0 MiB of VRAM.
* **MTP at 512k is a dead end**: it needs 2.0 GiB, so the cache has to drop to 2800–3000 MiB, and
  the best decode it produces (70.4 greedy at `n-max 2`) is within noise of the non-MTP 67.0 while
  prefill falls from 246 → 78 tok/s. Shipped without MTP.

---

## 5. 256k sweep (`-c 262144`)

| Config | `-ub` | `-t` | op-offload | MoE cache | greedy | `temp 1.0` | prefill 4k | TTFT (s) | VRAM free |
|---|---|---|---|---|---|---|---|---|---|
| baseline, no cache | 64 | 7 | off | — | 25.8 | — | 81.9 | 50.4 | 7512 |
| cache 6800, op-offload | 64 | 7 | on | 6800 | 72.3 | 58.9 | 183.1 | 22.5 | 678 |
| cache 7200, op-offload | 64 | 7 | on | 7200 | 72.2 | — | 181.8 | 22.7 | 274 |
| cache 6600, ub 128, op-offload | 128 | 7 | on | 6600 | 72.3 | 61.0 | 282.6 | 14.6 | 794 |
| cache 5800, ub 256, op-offload | 256 | 7 | on | 5800 | 71.4 | — | 319.1 | 12.9 | 1444 |
| hybrid `-ot` cheap-6, cache 4100 | 64 | 7 | on | 4100 | 67.7 | — | 217.1 | 19.0 | 2078 |
| cache 7000, ub 128, op-offload | 128 | 7 | on | 7000 | 72.0 | — | 268.9 | 15.3 | 394 |
| cache 6800, ub 256, op-offload | 256 | 7 | on | 6800 | 73.2 | — | 329.1 | 12.5 | 446 |
| cache 6600, ub 128, op-offload, 6 threads | 128 | 6 | on | 6600 | 72.5 | — | — | — | 794 |
| cache 6600, ub 128, op-offload, 8 threads | 128 | 8 | on | 6600 | 73.0 | — | — | — | 794 |
| hybrid `-ot` cheap-6, cache 6100 | 64 | 7 | on | 6100 | 72.9 | — | 257.0 | 16.1 | 80 |
| cache 6800, ub 256, op-offload (rerun) | 256 | 7 | on | 6800 | 72.4 | 61.4 | **418.6** | **9.9** | 446 |
| cache 7000, ub 256, op-offload | 256 | 7 | on | 7000 | 72.2 | — | 304.9 | 13.5 | 242 |
| cache 6800, ub 256, op-offload, 8 threads | 256 | 8 | on | 6800 | 71.8 | — | — | — | 446 |
| MTP `n-max 1`, cache 5500 | 64 | 7 | on | 5500 | 84.4 (82.8 % acc) | 66.1 | 201.9 | 20.4 | 722 |
| MTP `n-max 2`, cache 5500 | 64 | 7 | on | 5500 | 85.8 (70.2 % acc) | — | 177.2 | 23.3 | 720 |
| MTP `n-max 2`, cache 5800 | 64 | 7 | on | 5800 | 88.5 (70.2 % acc) | 63.2 | 207.9 | 19.8 | 416 |
| MTP `n-max 2`, cache 6000 | 64 | 7 | on | 6000 | 90.1 (70.2 % acc) | — | 179.0 | 23.1 | 210 |
| MTP `n-max 1`/`2`, cache 6200 | 64 | 7 | on | 6200 | **OOM** (16–18 MiB free, health check lost) | — | — | — | — |
| **MTP `n-max 1`, cache 5800 (shipped)** | **64** | **7** | **on** | **5800** | **84.6 (82.8 % acc)** | **68.7** | **207.4** | **19.9** | **418** |

Reading the sweep:

* The no-MTP ceiling at 256k is ~72–73 tok/s (7200 MiB cache, 274 MiB free). MTP adds +12 tok/s
  greedy and +8 tok/s stochastic for 1.4 GiB, and the cache has to fall 7200 → 5800 MiB to pay
  for it. That is still a clear win, unlike at 512k.
* **Greedy ranking and stochastic ranking disagree** — `n-max 2` at cache 6000 posts the best
  greedy number in the whole project (90.1 tok/s) but loses under `temp 1.0`. See the A/B below.
* `-ub 256` gives the best prefill in the project (419 tok/s, 9.9 s TTFT at 4k) but costs cache
  and ~1 tok/s of decode. Worth it for ingestion-heavy workloads, not for chat.

---

## 6. A/B tiebreaker: `--spec-draft-n-max 1` vs `2` (26 samples per arm)

Interleaved A/B/A/B/… runs, identical cache (5800 MiB), `-ub 64`, `-t 7`, `--op-offload`,
production sampling `temp 1.0 / top-p 0.95 / top-k 20 / min-p 0`.

### Per-run detail

| Run | `n-max` | samples per run | greedy | `temp 1.0` median | acceptance |
|---|---|---|---|---|---|
| TIE-a | 1 | 6 | 84.56 | 67.79 | 82.8 % |
| TIE-b | 2 | 6 | 86.96 | 71.57 | 70.2 % |
| TIE2-a | 1 | 10 | 84.12 | 68.77 | 82.8 % |
| TIE2-b | 2 | 10 | 87.91 | 64.39 | 70.2 % |
| TIE2-c | 1 | 10 | 84.74 | 70.86 | 82.8 % |
| TIE2-d | 2 | 10 | 86.46 | 67.10 | 70.2 % |

### Pooled result

| Arm | n | greedy (mean of run medians) | `temp 1.0` median | `temp 1.0` mean | min | max | stdev | acceptance |
|---|---|---|---|---|---|---|---|---|
| **`n-max 1`** | **26** | 84.5 | **68.72** | **67.86** | 46.9 | 83.1 | 9.90 | **82.8 %** |
| `n-max 2` | 26 | **87.0** | 67.10 | 64.00 | 32.4 | 78.6 | 11.72 | 70.2 % |

`n-max 2` wins greedy by 2.5 tok/s and loses stochastic by 1.6 (median) / 3.9 (mean), with a worse
tail (32.4 vs 46.9 tok/s) and higher variance. Acceptance under greedy is not predictive of
acceptance under sampling, because a rejected second draft wastes a batch slot *and* the sampled
continuation diverges further. **Shipped: `n-max 1`.**

---

## 7. Live `llama-swap` swap validation

Four back-to-back transitions, real HTTP requests through the proxy, `ttl: 0`, one 12200 MiB
capacity pool:

| Transition | proxy swap (s) | request wall incl. load (s) | greedy decode | `temp 1.0` decode | VRAM after (used / free) | loaded model reported |
|---|---|---|---|---|---|---|
| startup → 256k (preloaded) | 1.0 | 14.5 | 81.5 | 59.7 | 11972 / 316 | `qwen4-gsq-256k`, ctx 262144 |
| 256k → 512k | 2.0 | 37.3 | 66.4 | 52.8 | 12002 / 286 | `qwen4-gsq-512k`, ctx 524288 |
| 512k → 1M (via alias `qwen4-gsq-rco`) | 37.1 | 37.0 | 34.9 | 33.0 | 12236 / 52 | `qwen4-gsq-1m`, ctx 1048576 |
| 1M → 256k | 2.0 | 42.1 | 84.9 | 60.2 | 11972 / 316 | `qwen4-gsq-256k`, ctx 262144 |

Answer coherence was verified on every transition (same prompt, technically correct output). The
first decode sample of every arm is a cold outlier (24.4–33.2 tok/s) and must be discarded:
greedy samples for the 1M arm were 24.36, 34.79, 35.06, 35.24, 34.74, 35.07.

Second validation pass, short factual requests (state capitals), to catch alias/staleness bugs
rather than measure throughput:

| Request order | requested id | resolved model | wall (s) | decode | generated | VRAM after |
|---|---|---|---|---|---|---|
| 1 | `qwen4-gsq-512k` | `qwen4-gsq-512k` | 40.1 | 17.4 (97 tok) | 97 tok | 11990 / 298 |
| 2 | `qwen4-gsq-rco` (alias) | `qwen4-gsq-1m` | 43.3 | 13.5 (83 tok) | 83 tok | 12212 / 76 |
| 3 | `qwen4-gsq-256k` | `qwen4-gsq-256k` | 45.1 | 18.7 (88 tok) | 88 tok | 11928 / 360 |

Wall times here are dominated by the load (36–42 s), which is exactly the number a client sees on
the first request after a swap. The alias resolved to the 1M profile as configured, and no request
was served by a profile with the wrong context size.

---

## 8. Summary

| Profile | `-c` | decode greedy | decode `temp 1.0` | prefill 4k | MoE cache | MTP | `-ub` / op-offload | VRAM free |
|---|---|---|---|---|---|---|---|---|
| 1M baseline | 1048576 | 30.2 | 27.7 | — | none | no | 128 / on | — |
| `qwen4-gsq-256k` | 262144 | **84.9** | **68.7** | 202 | 5800 | `n-max 1` | 64 / on | 316 |
| `qwen4-gsq-512k` | 524288 | **67.0** | **56.2** | 250 | 4600 | no | 128 / on | 286 |
| `qwen4-gsq-1m` | 1048576 | **39.9** | **35.1** | 53 | 448 | no | 16 / off | 52–56 |

Relative to the baseline: **+181 % / +148 %** at 256k, **+122 % / +103 %** at 512k, **+32 % / +27 %**
at 1M. The 1M profile is the same context as the baseline and is still faster, because the dynamic
MoE cache is strictly better than a static layer offload even when it only gets 448 MiB.

---

## 9. 2026-12-09 — multi-slot 128k, Strata v0.2.29, and the PLE/engram sweep

A second experiment, run after the three-profile layout above was already working. The goal was a
**4-slot 128k** serving profile (four concurrent requests on one card) plus a 1M long-context
fallback. Everything in this section was measured on 2026-12-09 on the same machine
(RTX 3060 12 GB, 8 vCPU Zen 4, **15 GiB** RAM, 0 B swap).

Method, for this section only: a fresh backend per arm, then `bench_multislot.py v2` against
`/v1/chat/completions`. Four scenarios are reported — `c1` (one request, ~2000-token prompt),
`c2` (two requests sharing a ~4000-token system prompt), `c4` (four requests, same shared prompt),
`c1 long` (one request, ~15.9k prompt) — 256 generated tokens each, `temp 0.7`. Each run starts with
a warm-up on a *different* corpus so the MoE expert cache is hot but no measured prefix is reused.
`free` VRAM is the minimum observed at idle before the run.

### 9.1 Baseline: `-ub 128` (llama.cpp fork, 4 slots)

`rd_prod_ub128_stable.json` — `-c 262144 -kvu --kv-unified-per-slot 131072 -np 4 -ub 128
--moe-cache-mib 4400 --op-offload`, 4 slots × 131072.

| Metric | Value |
|---|---|
| warm-up prefill / decode | 397.5 / 53.3 tok/s |
| `c1` decode / prefill / TTFT | 42.1 tok/s / 284.2 tok/s / 7.12 s |
| `c2` decode / prefill | 31.5 / 205.8 tok/s |
| `c4` decode / aggregate | 17.0 / 32.6 tok/s |
| `c1 long` decode / prefill | 57.4 / 418.6 tok/s |
| VRAM idle used / free | 11956 / 332 MiB |

### 9.2 `-ub 512 --moe-cache-mib 4400`

Same profile, ubatch raised to 512 (`rd_prod_ub512_stable.json`). Prefill roughly doubles; decode
is flat to slightly worse, which is the expected trade on this card.

| Metric | `-ub 128` | `-ub 512` | Δ |
|---|---|---|---|
| warm-up prefill | 397.5 | **771.8** | +94 % |
| `c1` prefill / TTFT | 284.2 / 7.12 s | **417.5 / 4.85 s** | +47 % |
| `c1` decode | 42.1 | 42.7 | +1 % |
| `c2` decode / prefill | 31.5 / 205.8 | 29.5 / **360.4** | prefill +75 % |
| `c4` decode / aggregate | 17.0 / 32.6 | **19.6 / 44.4** | aggregate +36 % |
| `c1 long` decode / prefill | 57.4 / 418.6 | 57.3 / **810.1** | prefill +94 % |
| VRAM free | 332 | 406 | +74 MiB |

### 9.3 PLE table swapped to `engram-IQ4_NL`

The 38.15 GiB BF16 n-gram PLE table was replaced by the **IQ4_NL engram** variant
(10.7 GiB on disk, `--ple .../engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`), keeping the
`-ub 512 --moe-cache-mib 4400` flags (`rd_b2a_engram_iq4nl.json`).

| Metric | BF16 n-gram | **engram IQ4_NL** | Δ |
|---|---|---|---|
| warm-up prefill / decode | 771.8 / 49.2 | 819.0 / 43.9 | prefill +6 % |
| `c1` decode / prefill / TTFT | 42.7 / 417.5 / 4.85 s | **56.4** / 440.8 / 4.59 s | decode **+32 %** |
| `c2` decode / prefill | 29.5 / 360.4 | **34.3** / 386.7 | decode +16 % |
| `c4` decode / aggregate | 19.6 / 44.4 | 18.7 / **46.4** | aggregate +4 % |
| `c1 long` decode / prefill | 57.3 / 810.1 | **62.7** / 819.5 | decode +9 % |
| VRAM free | 406 | 418 | +12 MiB |
| PLE on disk | 38.15 GiB | **10.7 GiB** | −72 % |

This is the change that made the 128k profile usable: a 3.6× smaller PLE with *better* decode,
because the per-layer-embedding lookups stop dominating the fault path. Shipped.

### 9.4 Negative result: `--ple-cache-mib` costs more than it saves

The PLE table is host-resident, so caching it in VRAM looked like the obvious next win. It is not.

| Arm | PLE cache state (server log) | `c1` decode | `c4` decode / aggregate | `c1 long` decode | VRAM free |
|---|---|---|---|---|---|
| control, `--ple-cache-mib 0` | off | 38.6 | **21.1 / 45.9** | 60.4 | 418 |
| `--ple-cache-mib 128` | active, 128.0 MiB, 524288 slots of 256 B | 36.5 | 13.0 / 34.9 | 41.4 | 424 |
| `--ple-cache-mib 512` | active, 512.0 MiB, 2097152 slots of 256 B | 34.1 | 12.2 / 34.5 | 42.8 | 418 |
| `--ple-cache-mib 1024` | `could not allocate 1024 MiB, disabled` | 59.2 | 19.0 / 46.5 | 60.2 | 424 |
| `--ple-cache-mib 2048` | `could not allocate 2048 MiB, disabled` | 59.3 | 18.8 / 46.6 | 59.6 | 424 |

Two separate findings:

* **Above 512 MiB the cache never even engages.** At 1024 and 2048 MiB the load path logs
  `PLE cache: could not allocate 1024 MiB, disabled` (and the same at 2048) — the VRAM is already
  committed to weights, KV and the MoE cache, so the request is dropped and the arm silently runs
  as a control. Those two rows are therefore *not* a measurement of a PLE cache; they are the
  fork's build `b13147` control, and they are not comparable to the `b13148` rows above them
  (note the build change in `server.build_info`).
* **Where the cache does engage, it is a clear regression**: at 128 and 512 MiB, `c4` decode falls
  from 21.1 to 13.0 and 12.2 tok/s (−38 % and −42 %) and `c1 long` from 60.4 to 41.4 / 42.8.
  Caching 128–512 MiB of a 10.7 GiB table evicts MoE experts from the same VRAM budget and the
  hit rate never recovers the difference — on a 15 GiB host with **0 B swap**, the PLE is also
  already served from page cache, so the cache is buying a copy of data that was cheap to reach.

Shipped **without** `--ple-cache-mib`.

### 9.5 Strata v0.2.29 — S1: 4 slots × 128k

A different engine for the same 128k shape: Strata v0.2.29 (`strata-q4-lite` engine 0.1.77) serving
`Qwen4-35B-A3B-Compact.strata` with `--parallel 4` on :8140 (`rd_c_strata_128k.json`).
`server.build_info` = `Strata strata-q4-lite-serve-0`, 4 slots × 131072.

| Metric | llama.cpp `-ub 512` + engram | **Strata v0.2.29** | Δ |
|---|---|---|---|
| warm-up prefill / decode | 819.0 / 43.9 | **959.0 / 61.6** | prefill +17 %, decode +40 % |
| `c1` decode / prefill / TTFT | 56.4 / 440.8 / 4.59 s | **64.8 / 964.5 / 2.10 s** | decode +15 %, prefill **2.2×** |
| `c2` decode / prefill | 34.3 / 386.7 | 32.6 / **933.5** | prefill 2.4× |
| `c4` decode / aggregate | 18.7 / 46.4 | 18.0 / 32.2 | −31 % aggregate |
| `c1 long` decode / prefill | 62.7 / 819.5 | 63.0 / **937.1** | prefill +14 % |
| VRAM idle used / free | 11870 / 418 | 11656 / **632** | +214 MiB free |

Single-stream prefill is in a different class (~935–965 tok/s vs ~440–820), and it does that with
*more* free VRAM. The cost is concurrency-4 aggregate throughput on 4k-token shared prompts
(32.2 vs 46.4 tok/s), which is why the c4 path was re-measured on short prompts in S2 below — there
Strata posts 44.9 tok/s aggregate, so the S1 `c4` figure is the long-prompt case, not the
short-request serving case.

### 9.6 Strata S2 — serving-contract gates

`rd_c_strata_s2_tools.json`, cold start before the gate (`cold_start_note`), verdict **PASS**,
`failed_gates: []`, `critical_failed: []`, 29.3 s total. VRAM at start 358 used / 11929 free /
50 °C; at end 10600 used / **1687 free** / 63 °C.

| Gate | Result | Evidence |
|---|---|---|
| S2.0 ready | pass | engine ready in 18.0 s |
| S2.1 tool call, non-stream | pass | `finish_reason: tool_calls`, 1 call `read_file{"path":"/etc/hostname"}`, 43 tok in 1.47 s (29.3 tok/s) |
| S2.2 tool call, stream | pass | `finish_reason: tool_calls` over 18 chunks, 1 call `run_command{"command":"uname -s"}` reassembled from 1 id chunk + 7 arg chunks, 37 tok in 1.20 s (31.0 tok/s) |
| S2.3 multi-turn `tool` role | pass | tool result fed back as role `tool`, answer “The hostname is **skynet**.”, 0.69 s |
| S2.4 concurrency 4 | pass | 4/4 ok, wall 4.22 s, **44.9 tok/s aggregate**, per-call 11.2 / 12.3 / 11.9 / 9.5 tok/s |
| S2.5 code/JSON quality | pass | valid JSON (`language`, `fn`, `returns`, `examples`), 171 tok in 2.95 s (57.9 tok/s) |
| S2.6 container compatibility | pass | engine dir `/models-cache/strata-test/engine`, reports `strata-q4-lite 0.1.77`, `OKVER` |

The two gates worth calling out: tool-call *streaming* reassembles correctly (id chunk + 7 argument
chunks into one well-formed `tool_calls` delta sequence), and the OpenAI `tool` role round-trips,
which is what agent clients actually depend on.

### 9.7 Warm-up curve: no cold-start penalty

Reported by the run that closed S2: successive single-stream requests after a fresh engine start

**49.9 → 57.8 → 63.1 → 68.5 tok/s**

so the profile climbs to its plateau within about four requests and never shows a cold-start
penalty (no sub-30 tok/s first token). The archived cold-start log corroborates it — the first
three completed requests after `ready:` came in at 62.2, 62.9 and 65.1 tok/s
(`logs/s2-strata-cold.log`), and the independent round-trip script measured 65.6 and 68.3 tok/s
warm, 63.2 and 66.0 tok/s after a 1M round trip.

### 9.8 Swap cost, 128k ↔ 1M

`rd_c_strata_roundtrip.json`, through `llama-swap` on :11434. `swap_s` is model load time.

| Step | Swap | Result |
|---|---|---|
| → `qwen4-gsq-128k` | 0.3 s | already resident (preloaded), 10600 used / 1687 free |
| 128k warm decode / tool call | — | 65.6 tok/s (39 tok, 0.88 s) / `read_file` at 68.3 tok/s |
| 128k concurrency 4 | — | 4/4 ok, wall 2.59 s, 24.2 / 28.7 / 25.6 / 22.1 tok/s |
| → `qwen4-gsq-1m` | **51.9 s** | 12188 used / 99 free |
| 1M warm 1 / warm 2 | — | 6.3 tok/s (cold, `finish: length`) / 12.8 tok/s, prefill 30.7 |
| → `qwen4-gsq-128k` | 21.8 s | 10522 used / 1765 free |
| 128k after round trip | — | 63.2 tok/s decode, tool call at 66.0 tok/s |

The 1M profile is expensive to enter (52 s) and its decode is ~6–13 tok/s, which is why it is
`ttl: 300` rather than resident: it is a long-context fallback, not a serving profile.

### 9.9 What shipped on 2026-12-09

| Profile | Engine | Context | Slots | Resident | Decode |
|---|---|---|---|---|---|
| `qwen4-gsq-128k` | Strata v0.2.29 (`strata-q4-lite` 0.1.77) | 4 × 131072 | 4 | yes (`ttl: 0`, preloaded) | 61.6–68.5 tok/s single, 44.9 aggregate @ c4 |
| `qwen4-gsq-1m` | llama.cpp fork `llama-cpp-qwen4-opt-sm86-znver4` | 1048576 | 1 | no (`ttl: 300`) | 6–13 tok/s, 52 s to load |

Both are served by one `llama-swap` on `:11434`; `config/llama-swap.yaml` in this repo is that exact
configuration. The 256k and 512k profiles from sections 4–5 are **no longer deployed** — the 4-slot
128k Strata profile replaced both, because it is faster per stream, carries the same concurrency,
and holds four 128k slots at once.

### 9.10 Ola 4 — tuning Strata to 99 % and a real 1M test

`rd_wave4_strata_99pct.json` (2026-12-09T22:53:48Z). The question was how much of the model's expert
bytes could be moved onto the card before something broke. Method: `llama-swap` stopped for every
arm and the engine started directly on the host, so no proxy shares the GPU; NVML sampled every
50 ms and the **minimum** reported per scenario; same three prompts as §9 (`c1_short` 2000 tok,
`shared_system` 4000 tok, `c1_long` 15895 tok).

The lever that matters is `--vision-reserve-mib`, not the ones that sound like they should matter.
The expert floor is `640 + reserve`, so the flag is really "how many MiB do I keep free of experts".
`--vram-reserve-mib`, `--vram-budget`, `--vram-cap-mib`, `--expert-frac` and `--expert-order` are all
accepted and **ignored** in this build (0.94 and 94 both left the floor at 640 and the split at
87.7 %).

| Arm | Change | Floor | KV | Experts on card | `c1` prefill / decode | `c4` aggregate | `c1 long` prefill / decode | NVML free |
|---|---|---|---|---|---|---|---|---|
| T0 | `k8v4`, reserve 1137 | 1777 | 1.00 GiB | 71.6 % (3093/4095) | — / — | 14.4 tok/s | 628.3 / 85.9 | 1330–1690 |
| T1 | reserve 460 | 1100 | 1.00 GiB | 81.1 % (3431/4095) | 945.2 / 63.0 | 36.7 tok/s | 933.3 / 61.7 | 1016 |
| T1b | reserve 0 | 640 | 1.00 GiB | **87.7 %** (3661/4095) | 953.5 / 63.2 | 37.0 tok/s | 932.8 / 62.1 | 556 |
| T2a | `--mtp` + `--spec 2` | 2459 | 0.70 GiB | 63.1 % (2792/4095) | 760.0 / 54.6 | 33.5 tok/s | 774.4 / 49.6 | 1438–1518 |
| T2b | `--mtp` + `--spec 3` | 2459 | 0.70 GiB | 63.1 % (2792/4095) | 760.8 / 44.7 | 33.6 tok/s | 775.3 / 50.6 | 1436–1516 |
| T3a | `q4_0` KV, reserve 300 | 940 | 0.70 GiB | 84.6 % (3551/4095) | 960.8 / 63.0 | 37.1 tok/s | 956.5 / 61.9 | 858 |
| **FINAL** | `q4_0` KV, reserve 380 | **1020** | **0.70 GiB** | **83.6 %** (3511/4095) | **957.3 / 62.7** | **36.9 tok/s** | **952.4 / 61.4** | **938** |
| T4 | `--max-ctx 1048576`, `--parallel 1` | 1020 | 5.62 GiB (virtual) | 7618 ids in VRAM, 6.24 GiB | 810–859 / 52.6–57.8 | — | see the 1M table | 928 |

T0 is the pre-tuning production arm and its `c1` numbers are missing/cold (the warm re-run T0r gives
914.9 prefill / 62.2 decode), which is why T0r is in the JSON; the `c4` aggregate is the honest
comparison there.

**71.6 → 83.6 % of the expert bytes on the card** — 6186 → 7022 MiB of experts, about 0.8 GiB moved
out of pinned host memory and into VRAM — with **938 MiB** of NVML headroom left instead of 556.
T1b is the arm that shows why
`q4_0` KV is the interesting one: it buys the same prefill and decode with 382 MiB *more* free VRAM,
because the KV cache drops from 1.00 GiB to 0.70 GiB at 131072 tokens. T3a is slightly leaner
(84.6 %, 858 MiB); **FINAL** keeps 380 MiB of reserve so a full-length request still fits — that is
the 62 MiB trade that turns a benchmark winner into a serving profile.

MTP is rejected on evidence, not on principle. `--mtp` loads the drafter fine (weights 203.4 MiB
fp32, scratch + KV 249 MiB, load 1.5 s, reserve 1000 → 2159 MiB) and then **offers nothing**:
`drafts_offered: 0` and `drafts_accepted: 0` on both prompts, at `temperature 0.7` *and* at
`temperature 0`. The 2159 MiB reserve costs 21 points of experts and decode falls to 54.6 tok/s
(`--spec 2`) or 44.7 tok/s (`--spec 3`).

#### 1M is not a configuration limit

The 58k ceiling seen in §9 was an artifact of the 4-slot mixers arena (1236.5 MiB) plus the 1137 MiB
vision reserve. With `--parallel 1 --vision-reserve-mib 380` the same engine reports
`max_context 1048576` with a 5.62 GiB **virtual** KV reservation
(`kv: 0.08 of 5.62 GiB mapped under 20 pools`, grows with the context) and 7618 experts on the card.

| Target | Actual prompt | TTFT | Prefill | Decode | NVML free |
|---|---|---|---|---|---|
| 32000 | 23241 tok | 27.1 s | 858.7 tok/s | 57.8 tok/s | 928 |
| 131072 | 95101 tok | 117.4 s | 810.4 tok/s | 54.7 tok/s | 928 |
| 262144 | 190174 tok | 250.8 s | 758.4 tok/s | 52.6 tok/s | 928 |
| 580000 | 420724 tok | 636.9 s | 660.6 tok/s | 46.5 tok/s | 928 |
| 1120000 (→ ctx 1M) | **812404 tok** | **1499.5 s** | **541.8 tok/s** | **34.75 tok/s** | 928 |

So a single 812404-token request completes on a 12 GB card, at 34.75 tok/s decode. It is still
**slower than the llama.cpp 1M profile (39.9 tok/s, §8)**, so `qwen4-gsq-1m` stays on llama.cpp with
the `engram-IQ4_NL` table: Strata wins 128k by every metric and loses 1M by 13 %, and there is no
reason to run two engines for the same job.

#### Recall at length, and the 128k edge

| Check | Result |
|---|---|
| Needle at **108855** tokens, `q4_0` KV | recovered **`ZX-4471-QQ`**, `answer_ok: true`, TTFT 117.7 s, prefill 924.7 tok/s, decode 56.3 tok/s |
| 4-slot profile at **130592** tokens | completed, 0 OOM, NVML free flat at **937.7 MiB** — the elastic KV consumed 20 expert chunks instead of failing |
| S2 serving contract, re-run on FINAL (7 gates) | **PASS**, `failed_gates: []`: tool call stream + non-stream, `tool` role round-trip, c=4, code/JSON quality, container compat. VRAM 1013 free at start → 935 free at end, 54 → 63 °C |
| E2E through the public gateway (`https://<gateway-host>`, `qwen4-gsq-128k`, stream, `tools: [read_file]`) | HTTP 200, 42 SSE chunks, **TTFT 0.339 s**, `finish_reason: tool_calls`, 1 call `read_file(/etc/hostname)`, 1.24 s total |

#### What changed in production

| Thing | Value |
|---|---|
| `compact-128k.container.json` | `--kv q4_0`, `--vision-reserve-mib 380`, everything else unchanged (mirrored in this repo as `config/strata-compact-128k.json`) |
| `llama-swap.yaml` | `cmd` unchanged, wave-4 comment added; see [`config/llama-swap.yaml`](../config/llama-swap.yaml) |
| Live 128k profile | ready, 4 slots × 131072, `ttl: 0`, engine floor 1020 MiB, **83.6 %** experts, 937.7 MiB free at c=4, 36.8 tok/s aggregate |
| `skynet-keepalive.timer` | user unit, `OnCalendar=*:0/5` + `OnBootSec=3min`, linger enabled; `skynet-keepalive.sh` reads `/running` and reloads 128k with a 1-token request **only when nothing is loaded**. Both states verified: `ok: 1 model(s) already loaded` and `reloaded qwen4-gsq-128k: http 200` (20 s) |
| `qwen4-gsq-1m` | unchanged: llama.cpp + `engram-IQ4_NL`, `ttl: 300` |

One number to be careful with: the FINAL arm's own engine line reports **83.4 %**
(7022 of 8189 MiB, 8561 expert ids in VRAM); the live value recorded at cutover was **83.6 %**.
Both are the same configuration measured minutes apart — the difference is startup-time placement,
not a different flag set. The pre-tuning figure was 71.6 %.

### 9.11 Wave 6 (2026-12-11) — `--parallel 2` + `STRATA_NV_Q4` (FAST vs EXACT) under multi-session load

The 4-slot profile of §9.9/§9.10 was benchmarked one scenario at a time. Under real traffic it was
not: four and five concurrent agent sessions holding **60k–113k-token** prompts, each re-entering its
conversation every few minutes. That shape is pathological for `--parallel 4` for reasons that have
nothing to do with the card being too small:

* **Eager, non-graph batching.** Rows from different slots are stepped as one plain batch with no
  CUDA graph replay, so every step pays the launch path once per row.
* **Per-row mixers.** The mixers state arena scales with slot count (1236.5 MiB at 4 slots), and the
  mixer arithmetic itself is per row rather than per batch.
* **No MoE expert dedup below `B=8`.** Four rows routing into overlapping experts are fetched four
  times instead of once; the dedup pass only engages from eight rows up.
* **PCIe saturation on the expert zero-copy path.** Sampled RX reached 10.5 GB/s (median 1.2), i.e.
  the ~8.4 GB/s the path sustains was the ceiling on every prefill step.
* **Prefill/decode starvation.** A prefill row blocks the decode rows in the other slots, so
  interleaving degenerates into serialisation. Session-level median throughput at c=4 was
  **~10.6 tok/s**, well under the 12.4 tok/s the bench harness measures for the same shape.

Method: each arm written into `llama-swap.yaml`, service restarted clean, same probe suite through
the proxy — `c1` at ~1.5k / ~12.3k / ~4k (code-edit) prompts, `c2` two 8k streams, `c4` four 16k
streams plus a turn 2 on two of them, 256 generated tokens each. NVML sampled every 50 ms by the
harness, **minimum** reported per arm. All four arms ran the same `0.1.78-kvfix` engine build; only
`--parallel` and the two `STRATA_NV_Q4*` env vars differ between them.

| Arm | `--parallel` | env | Experts on card | Mixers arena | NVML free min (`c4`) | Xid |
|---|---|---|---|---|---|---|
| **P4** (baseline, stock) | 4 | — | 84.5 % (8650/10240) | 1236.5 MiB | 933 MiB | 0 |
| **A** (FAST) | 2 | `STRATA_NV_Q4=1` | 93.8 % (9611/10240) | 370.8 MiB | 325 MiB | 0 |
| **Aex** (EXACT, deployed) | 2 | `+ STRATA_NV_Q4_EXACT=1` | **96.1 %** (9838/10240) | 370.8 MiB | **423 MiB** | 0 |

| Arm | `c1` prefill 1.5k / 12.3k / code | `c1` decode | `c2` aggregate | `c4` aggregate | `c4` wall | `c4` TTFT median | turn-2 wall |
|---|---|---|---|---|---|---|---|
| P4 | 845.5 / 881.7 / 925.5 | 60.5–61.3 | 25.0 | 12.4 | 82.8 s | 62.6 s | 46.4 s |
| A | **999.4 / 1008.4 / 1063.6** | 61.5–62.7 | **27.7** | **16.2** | **63.2 s** | **46.7 s** | **28.4 s** |
| Aex | 905.4 / 912.2 / 953.3 | 61.7–63.1 | 25.9 | 14.8 | 69.1 s | 51.2 s | 30.0 s |
| Δ A vs P4 | +18.2 / +14.4 / +14.9 % | flat | +10.7 % | **+30.9 %** | −23.6 % | −25.4 % | −38.9 % |
| Δ Aex vs P4 | +7.1 / +3.5 / +3.0 % | flat | +3.2 % | **+19.7 %** | **−16.5 %** | −18.2 % | **−35.3 %** |

The turn-2 rows emitted 247 / 256 / 180 tokens respectively, so that wall time mixes the re-prefill
of the extended context with differing amounts of decoding — most of the −35 % is the cheaper
re-prefill, not a faster decode. The `c4` aggregate is the cleanest single number: **two slots serve
four streams better than four slots did**, because 4 rows below `B=8` dedup nothing and 2 rows turn
the freed 866 MiB of arena into experts.

`Aex-prod`, the re-run taken minutes later against the live service rather than a scratch config,
reproduced `Aex` within noise: 14.79 tok/s aggregate, 69.23 s wall, 9830 experts, 423 MiB free. That
pair is why the placement figure above is quoted as a range (96.0–96.1 %, 9830–9838 of 10240).

#### Why EXACT (Aex) shipped and not FAST (A)

| | A (FAST) | Aex (EXACT) |
|---|---|---|
| `c1` prefill at 12.3k | 1008.4 tok/s | 912.2 tok/s |
| `c4` aggregate | 16.2 tok/s | 14.8 tok/s |
| NVML free min at `c4` | 325 MiB | **423 MiB** |
| Greedy output vs stock engine | diverges | **bit-identical** |
| Experts on card | 93.8 % | **96.1 %** |

FAST is the faster arm — a further ~10 % prefill — but 325 MiB of headroom sits below the 400 MiB
floor this host holds to absorb a full 131072-token request, and its numerics diverge from stock,
which would make every number in §9 incomparable. EXACT keeps greedy output bit-identical to the
stock engine, still beats P4 on prefill (+7 %), `c4` aggregate (+19.7 %), `c4` wall (−16.5 %) and
turn-2 wall (−35.3 %), and holds 423 MiB. The S2 serving gate — non-stream `tool_calls`, streaming
tool-call assembly, multi-turn `tool` role — **PASS** on all four arms, and the Xid counter was
12 → 12 (0 Xid) on every arm including the live one.

#### Why `--parallel 1` (arm B) failed

One slot would free another ~370 MiB of arena, so it was the next thing to try. It does not survive
the host. The RAM budget the engine derives after placing the experts grows as slots shrink — 7.5 GiB
at 4 slots, 11.3 GiB at 2 — and with a single slot that budget is large enough that Strata stops
declining and maps the 10.7 GiB PLE table into host RAM instead of leaving it on the drive. On a
**15.6 GiB, 0 B swap** box the kernel killed it before it reported ready:

```
Out of memory: Killed process (strata-q4-lite) total-vm:32675712kB,
  anon-rss:1421720kB, file-rss:6811804kB
```

Arm B produced no JSON and the deployed profile stayed at 2 slots. `--parallel 2` is the floor here,
not a preference.

#### Why `conversation_cache`, `--suffix-draft` and `--dflash2` are not enabled

All three latency levers that look obvious for multi-turn agent load are unavailable on
`0.1.78-kvfix`:

* `conversation_cache` and `--suffix-draft` are dropped by the launcher —
  `qwen4_kind.strata_engine_args` is an allowlist, and unknown args are discarded silently.
* `--conversation-cache-mib` is accepted and **ignored** on `q4-lite`: every arm's JSON reports
  `conversation_cache.enabled: false` and `requests_reused: 0` over 104k prompt tokens.
* `--dflash2` rejects `--parallel > 1` — it wants the slot to itself — and needs 0.72–0.89 GiB of
  VRAM, which a 96 %-expert placement does not have.

So the multi-session win came from placement economics (one slot's worth of arena turned into expert
weights, plus expert dedup that a 2-row batch can actually reach), not from drafting or prompt-cache
reuse.

#### Instrumentation this wave needed

Two measurement fixes came with it. `/usr/bin/nvidia-smi` was a package stub with non-functional
NVML, so `--query-gpu=memory.free` returned nothing; it is now a small ELF shim linked against
`libnvidia-ml.so.1` that serves exactly the fields this harness reads (`memory.total/used/free`).
And metrics had to survive a swap: the engine's own `/metrics` vanish whenever `llama-swap` unloads
the profile, so the scrape target is `/upstream/qwen4-gsq-128k/metrics/prometheus` on the gateway,
which proxies to whichever upstream currently serves that model and returns the `llamacpp:*` counters
(verified live: `prompt_tokens_total 104362`, `tokens_predicted_total 2597`).

#### What changed in production

| Thing | Value |
|---|---|
| `llama-swap.yaml` 128k `cmd` | `--parallel 4` → **`--parallel 2`** |
| `llama-swap.yaml` 128k `env` | `STRATA_NV_Q4=1` and `STRATA_NV_Q4_EXACT=1` added; see [`config/llama-swap.yaml`](../config/llama-swap.yaml) |
| `compact-128k.container.json` | unchanged from §9.10 (`--kv q4_0`, `--vision-reserve-mib 380`); only `exe` differs — live points at `/opt/llama/strata-v0.2.29-kvfix/strata-q4-lite` (0.1.78), the repo mirror keeps the `component:` form |
| Live 128k profile | ready, 2 slots × 131072, `ttl: 0`, **96.0 %** experts (9830/10240), 423 MiB free at `c4`, 14.8 tok/s aggregate, 0 Xid |
| `qwen4-gsq-1m` | unchanged: llama.cpp + `engram-IQ4_NL`, `ttl: 300` |

The run config mirror in this repo, `config/strata-compact-128k.json`, differs from the live file in
exactly two keys: `exe`, kept in the portable `component:strata-q4-lite/strata-q4-lite` form instead
of the host's absolute `kvfix` path, and the host-only `log` path.

### 9.12 Wave 7 (2026-12-12) — 104.6 tok/s @ 256k + real multimodal vision + DFlash2 + objective quality suite + the REAP-128 PPL exposé

Wave 6 ended with a 2-slot 128k profile because one slot did not survive the host and because
DFlash2 needs the slot to itself. Wave 7 did not tune the same configuration harder; it removed the
two things that were blocking, and both turned out to be reserve accounting rather than hardware:

* **`--ram-reserve-mib 8192` keeps the 10.7 GiB PLE table on the drive**, so one slot no longer
  needs 10.7 GiB of host RAM it does not have. That unlocks `--parallel 1` — which is what DFlash2
  needed — and one slot's mixers arena plus the freed arena becomes expert weights.
* **`--vision-reserve-mib 768` at 262144** is the vision floor; at the wave-6 value of 380 MiB the
  picture forward dies inside `gdn_run(conv)`.

The profile that shipped is one slot × **262144** tokens, `--kv q4_0`, DFlash2 on the
`q4_0-selq4` pack (`--spec 6 --draft-conf 0.60`), **FAST** (`STRATA_NV_Q4=1`, no
`STRATA_NV_Q4_EXACT`), **95.7 % of the expert bytes on the card** (7884 of 8189 MiB) and a real
multimodal path. `qwen4-gsq-128k` keeps its name and gains the aliases `qwen4-gsq-256k`,
`qwen4-256k` and `qwen4-wave7`. (Later on 2026-12-12 the primary name was promoted: the profile is
now served as **`qwen4-gsq-256k`** and `qwen4-gsq-128k` became the compatibility alias — see the
production table below. Every measurement in this section was taken while the primary key was still
`qwen4-gsq-128k`; the alias resolves to the same upstream, so the arms are unchanged.)

Method: every arm measured through the same client harness
([`benchmarks/wave7_shootout.py`](wave7_shootout.py)) against the live gateway on `:11434`, temperature
0.0, seed 1234, streamed SSE, one discarded warm-up pass. Decode is
`(completion_tokens - 1) / (end - ttft)` on client deltas, so every arm is measured the same way
regardless of engine. NVML sampled every 50 ms by the harness, **minimum** reported. Quality and
coding are re-graded by executing the model's own code against hidden tests — nothing below is a
judgement of how a reply looked. The three harnesses ship with this repo:
[`wave7_shootout.py`](wave7_shootout.py), [`quality_battery.py`](quality_battery.py) and
[`vision_gate.py`](vision_gate.py).

#### What wave 7 changed

| Knob | Wave 6 (P2, deployed) | Wave 7 (deployed) | Why |
|---|---|---|---|
| Slots | `--parallel 2` | **`--parallel 1`** | DFlash2 rejects `--parallel > 1`; possible once the PLE table stays on the drive |
| Context | 2 × 131072 | **262144** | the alias set now covers 256k on the serving profile |
| Host RAM reserve | none | **`--ram-reserve-mib 8192`** | PLE table (10.7 GiB) stays on the drive instead of being mapped |
| Vision reserve | 380 MiB | **768 MiB** | at 262144 a picture forward OOMs the card at 380 |
| Drafting | none | **DFlash2**, `q4_0-selq4`, `--spec 6 --draft-conf 0.60` | 65 % draft acceptance ⇒ the decode win |
| `STRATA_NV_Q4_EXACT` | `1` (EXACT) | **off** (FAST) | on sm_86 EXACT turns off `win_tc_on` *and* `lru_on` — see below |
| Engine | 0.1.78-kvfix | **0.1.78, wave-7 build 7db50583** (`/opt/llama/strata-wave7/strata-q4-lite`) | DFlash2 + vision on one slot |
| `STRATA_INSTALL_DIR` | — | **`/tmp/strata-install`** | `/opt/llama` is read-only; without it the DFlash2 planner dies in `tuned_path(None)` |
| 1M `llama.cpp` build | `llama-cpp-qwen4-opt-sm86-znver4` (74) | **`llama-cpp-wave7-sm86-znver4`** (13212, `a60d83242`, `#34075 + #33695 + #33976`) | `LLAMA_QWEN4_PLE_CACHE=1` finally has the code behind it |

#### Speed: BEFORE / AFTER at every rung

`P2` is the wave-6 production profile (2 slots × 131072, EXACT). `EXACT` is the wave-7 file
(262144, DFlash2, 768 MiB vision reserve) run with `STRATA_NV_Q4_EXACT=1`. `FAST` is what is live now.

| Rung | Prompt | Engine | Decode tok/s | Prefill tok/s | TTFT |
|---|---|---|---|---|---|
| **2k** | — | P2 (wave 6) | 61.67 | 860.4 | 2.75 s |
| 2k | — | EXACT | 66.20 | 954.1 | 2.02 s |
| **2k** | 1928 tok | **FAST (live)** | **104.63** | **1061.3** | **1.82 s** |
| **4k code** | — | P2 (wave 6) | 60.68 | 932.2 | 4.87 s |
| 4k code | — | EXACT | 56.10 | 932.0 | 3.94 s |
| **4k code** | 3668 tok | **FAST (live)** | **72.69** | **1034.7** | **3.54 s** |
| **16k** | — | P2 (wave 6) | 61.75 | 937.3 | 20.23 s |
| 16k | — | EXACT | 65.84 | 939.8 | 16.38 s |
| **16k** | 15398 tok | **FAST (live)** | **94.68** | **1060.8** | **14.51 s** |
| **64k** | — | P2 (wave 6) | 60.83 | 912.5 | 83.93 s |
| 64k | — | EXACT | 64.14 | 916.3 | 67.76 s |
| **64k** | 62089 tok | **FAST (live)** | **87.57** | **1036.1** | **59.93 s** |
| **128k** | — | P2 (wave 6) | **HTTP 400** — prompt 144212 > 131072 | — | — |
| 128k | — | EXACT | 61.51 | 889.0 | 131.66 s |
| **128k** | 117039 tok | **FAST (live)** | **76.31** | **1003.5** | **116.63 s** |
| **256k** | — | P2 (wave 6) | not available | — | — |
| 256k | — | EXACT | 52.16 | 836.7 | 280.66 s |
| **256k** | 234844 tok | **FAST (live)** | **57.41** | **938.9** | **250.14 s** |
| **`c2`** | 2 × 7688 tok | P2 (wave 6) | 9.98 + 45.22 | 943.1 / 458.1 | 10.05 / 20.69 s |
| `c2` | 2 × 7688 tok | EXACT | 74.26 + 76.19 | 925.3 / 406.1 | 8.31 / 18.93 s |
| **`c2`** | 2 × 7688 tok | **FAST (live)** | **85.72 + 89.41** | **1051.2 / 443.2** | **7.31 / 17.34 s** |

| Rung | Δ P2 → FAST | Δ EXACT → FAST |
|---|---|---|
| 2k | **+69.7 %** | **+58.1 %** |
| 4k code | +19.8 % | +29.6 % |
| 16k | +53.3 % | +43.8 % |
| 64k | +44.0 % | +36.5 % |
| 128k | was a 400, now serves | +24.1 % |
| 256k | new | +10.1 % |
| `c2` (per-stream sum, **not** an aggregate — see below) | 55.2 → **175.1 tok/s** | 150.5 → **175.1 tok/s** |

The single number this wave is about is `EXACT → FAST = +58.1 %` at 2k. It is not a small
configuration delta: `STRATA_NV_Q4_EXACT=1` on sm_86 turns off **both** optimisations that the
wave-7 engine depends on — `win_tc_on`, the m16n8k32 Tensor Cores the DFlash2 verify pass runs on,
and `lru_on`, the VRAM LRU that keeps the ~4 % of experts living in pinned host memory hot. Without
DFlash2 verification on Tensor Cores the drafter stops paying for itself (draft acceptance
0.5125 in EXACT against 0.65 in FAST) and the decode plateau is 66.2 tok/s; with them it is
104.6 tok/s. The same switch also costs expert placement: the EXACT run's own engine line puts
**90.1 %** of the expert bytes on the card (7496 of 8189) where the live FAST profile reports
**95.7 %** (7884 of 8189), and it costs the whole 256k rung's throughput (52.2 → 57.4 tok/s).

Prefill never regressed: 938–1061 tok/s everywhere, against 836–954 in EXACT and 860–937 in P2,
which is what a 256k window with a 213 MiB drafter pack on the same card should look like.

Two footnotes so the table is not read as more than it is. The `4k code` rung is where DFlash2 pays
least (72.7 tok/s): a code-edit reply is long, high-entropy and full of tokens the drafter rarely
predicts, so acceptance drops. And the prompt lengths are not identical between arms — the harness
fills each rung to a token target and the tokenizer sees slightly different text at 2366 vs 1928
tokens for `c1_short` — so the columns compare rungs, not two copies of one prompt.

A third, added later because it was read the wrong way: **`85.72 + 89.41 = 175.1` is not a throughput
of 175 tok/s.** Those are two per-stream *decode* rates from a 2-stream run on a **single resident
slot**, and rates measured over two different decode windows cannot be added into an aggregate. The
slot serves the streams in turn, so wall-clock throughput is bounded by roughly one stream's rate —
about **87 tok/s** of decode, not twice that. The honest comparison against wave 6's multi-slot arms
still holds and is still decisive: **`~87 tok/s` on one serialized stream against `12.4–14.8 tok/s`
*aggregate* at `c=4`** is a 6–7× win, and it is why `--parallel 1` beats `--parallel 2/4` at every
concurrency a 12 GB card can serve. What it is not is a claim that one slot does two streams at once
— see [§9.16](#916) for what interleaving two long sessions actually costs in a real Pi trace.

#### Objective quality scorecard (FAST, live production)

**Hard quality battery — `7/8`** ([`quality_battery.py`](quality_battery.py); every task is graded by
executing or comparing against a reference computed in the harness, not by reading prose):

| # | Task | Result | Detail |
|---|---|---|---|
| 1 | hard multi-step combinatorics, exact integer | **FAIL** | expected 6252, reply contained no integer at all (`model None`, 36.8 s) |
| 2 | asyncio lost-update race, fixed module under hidden tests | PASS | no lost updates at 2/50/200/1000/500 concurrent increments (12.7 s) |
| 3 | sqlite window function with ties and NULLs | PASS | rows match (7), `DENSE_RANK` per region (10.9 s) |
| 4 | nested JSON extraction, exact schema | PASS | exact match, no extra keys (3.7 s) |
| 5 | DP edit distance with custom costs, hidden tests | PASS | 64 small cases + a 220×220 case, expected 371 (14.4 s) |
| 6 | knights and knaves, unique assignment | PASS | expected `ACD`, got `ACD` (37.2 s) |
| 7 | code review: exact lines of an off-by-one and a race | PASS | both findings exact (7.6 s) |
| 8 | agentic tool use: two tools, exact args, synthesis | PASS | `get_fx_rate` + `get_weather`, 230.0 EUR and 21.5 °C synthesised exactly (2.6 s) |

FAST scores **7/8 against EXACT's 6/8** on the same battery, which answers "does dropping the exact
path cost quality": at temperature 0 it does not. The EXACT run lost task 1 to a near-miss integer
(6204 against 6252) and task 2 to a traceback in the module it wrote; FAST lost only task 1, and
there it emitted no integer at all.

**Coding `pass@1` — `5/6`** (each reply's Python block is written to a temp dir and executed against
hidden unit tests in a subprocess with a 25 s budget):

| Task | Result | Detail |
|---|---|---|
| `intervals_weighted` | PASS | 7/7 checks |
| `ttl_lru_cache` | PASS | 4/4 checks |
| `dag_toposort` | PASS | 8/8 checks |
| `glob_matcher` | **FAIL** | 2/13 checks: `*.py` matched `main.pyc` (suffix rejection) |
| `rate_limiter` | PASS | 5/5 checks |
| `bug_fix_parse_duration` | PASS | 9/9 checks |

The one failure is a real behavioural bug rather than a truncation artefact: in EXACT the same task
failed as `timeout after 20s`, and in FAST the model finished in 32.6 s with 3107 generated tokens
and got 11 of 13 assertions right.

**Tool calling — `4/4` S2 serving contract:** non-stream `tool_calls`
(`name=get_weather args={"city": "Paris"}`), streamed tool-call delta reassembly (identical result
from deltas), multi-turn `tool` role round-trip (answer cites 17 °C), and schema-validated JSON
output (`status=degraded services=3 incident_count=2` under `response_format: json_schema`).

**Needle in a haystack — `2/2`:** 100k target PASS at 98152 prompt tokens (98.4 s round trip) and
200k target PASS at 197022 tokens (207.2 s). Both exact string matches; both are inside the 262144
window, which the wave-6 profile could not offer at all.

**Real vision — PASS.** A synthetic **400×200 PNG** (red rectangle `#dc1414` at x10–99, blue
`#143cdc` at x300–389, the digits `3060` in black 5×7 block glyphs at y72–127) sent as a
`data:image/png;base64` URL with a three-question prompt. Reply: **`(1) Red. (2) Blue. (3) 3060.`**
in **3.856 s** for 162 prompt tokens, **minimum 319 MiB free** across the call, 0 Xid. The same
picture went through the engine's own reader (`[vision] 1 picture(s), 78 picture rows, encoded in
1.58 s (gpu)`), so this is the real multimodal path and not a text-only proxy. The exact card is
generated by [`vision_gate.py`](vision_gate.py) pixel-for-pixel from the same geometry.

**Stability — `0 Xid`, `0 OOM`.** The Xid counter read 0 before the wave and 0 after; `dmesg` has
no Xid lines at all. No run in this section was OOM-killed, including the 1-slot starts that killed
wave 6. Harness telemetry over the live run: **295 MiB** minimum free VRAM, **170.07 W** peak,
**83 °C** peak, 8026 NVML samples, draft acceptance **0.65**.

#### The REAP-128 exposé: 2.21× worse PPL at a *higher* bit width

The tempting way to buy speed on a 12 GB card is to prune: keep 128 of the 256 experts and spend the
freed bytes on wider quantisation. Wave 7 built exactly that — **REAP-128, 50 % of the experts
pruned, 4.37 bpw**, DFlash2 enabled, same engine, same harness, both at 131072 and at 262144. It is
faster in some cells (prefill reaches 2165 tok/s at 256k) and it is not a usable model.

WikiText-2 perplexity, identical harness for both (llama.cpp `perplexity`, `n_ctx 512`, 30 chunks,
`batch 2048`, `n_seq 4`, true 4-bit K/V):

| Model | Experts | bpw | WikiText-2 PPL | vs shipped |
|---|---|---|---|---|
| **Qwen4-35B-A3B-GSQ-RCO IQ3_XXS** (shipped) | **256** (QAT) | ~3.4 | **6.18 ± 0.18** (`6.1815 ± 0.18181`) | — |
| REAP-128, true 4-bit | 128 (−50 %) | **4.37** | **13.66 ± 0.47** (`13.6579 ± 0.46737`) | **2.21× / +120.9 % worse** |

The pruning arm carries *more* bits per weight — 4.37 against ~3.4 — and is still more than twice as
perplexed. The damage is not quantisation, it is the missing 128 experts: capacity that the QAT
recipe trained into them cannot be recovered by spending bits on the survivors. Coding collapses in
the same direction:

| Window | Coding `pass@1` | What failed |
|---|---|---|
| 131072 | **3/6** | `glob_matcher`, `rate_limiter`, `bug_fix_parse_duration` — "no python block in reply" at `finish_reason=stop` |
| 262144 | **2/6** | `dag_toposort` (`module 'heapq' has no attribute 'heapo…'`), `glob_matcher` (`SyntaxError` on line 1), `rate_limiter` and `bug_fix_parse_duration` (no python block) |

Both arms fail the harness gate on `code pass@1 below 0.66`. Recall holds (100k needle PASS on both;
the 128k window cannot host the 200k case at all, the 256k one passes it) and tool calling stays
4/4 — which is exactly why a speed-only or tools-only benchmark would have shipped this model. The
verdict for anyone sizing this on 12 GB: **256 QAT experts at IQ3_XXS beat 50 % pruning even at true
4-bit**, and the bits you "save" by pruning do not buy back the perplexity.

#### Five fixes that were load-bearing

1. **`--ram-reserve-mib 8192` — the PLE table stays on the drive.** Wave 6 lost `--parallel 1` to an
   OOM kill (`anon-rss 1.4 GiB, file-rss 6.8 GiB` on a 15.6 GiB / 0-swap host) because with one slot
   the RAM budget after expert placement grew large enough that the engine stopped declining and
   mapped the 10.7 GiB table into host RAM. With the reserve the engine logs
   `PLE table: stays on the drive (10.7 GiB needs more than the 4.9 GiB of the RAM budget left after
   the experts)` and the start completes. This one flag is what makes the whole wave possible.
2. **`--vision-reserve-mib 768` at 262144.** The wave-6 value (380 MiB) is a 128k value: at 262144
   the picture forward runs out of card (`gdn_run(conv): out of memory`). 640 passes but leaves only
   187 MiB, so 768 is the floor that survives a picture *plus* a long prompt — measured minimum
   across the live vision call: 315–319 MiB free.
3. **`STRATA_INSTALL_DIR=/tmp/strata-install`.** The control plane resolves its data folder through
   the install root, and `/opt/llama` is mounted read-only, so without this the DFlash2 planner
   cannot create `/opt/llama/strata-v0.2.29/install` and the start dies in `tuned_path(None)`.
4. **CUDA 12 inside the container.** The wave-7 engine links `libcudart.so.12`, which the
   `llama-swap-cuda124` image does not ship;
   `LD_LIBRARY_PATH=/opt/llama/strata-wave7:/opt/llama/strata-v0.2.29-kvfix` supplies it. It is also
   what the engine's own `--features` / `--info` probes need — without it the control starts the
   engine *without the picture reader* and vision silently disappears rather than failing.
5. **`llama.cpp` wave-7 build for the 1M profile.** `llama-cpp-wave7-sm86-znver4` (build 13212,
   `a60d83242` "cache hot PLE rows in RAM and upload dequantized embeddings", carrying upstream
   `#34075 + #33695 + #33976`) is the first build where `LLAMA_QWEN4_PLE_CACHE=1` has the code
   behind it; the previous directory also bundled CUDA 13, which is the wrong runtime for this host.

#### Reproducing it

```bash
# speed + needle + coding + tools, against the live gateway, 262144 window
python3 benchmarks/wave7_shootout.py --name prod-wave7-fast-256k \
    --base-url http://127.0.0.1:11434 --model qwen4-gsq-256k --max-ctx 262144 \
    --metrics-url http://127.0.0.1:11434/upstream/qwen4-gsq-256k/metrics \
    --nvml-cmd '/usr/bin/nvidia-smi --query-gpu=memory.free,power.draw,temperature.gpu --format=csv,noheader,nounits' \
    --out-json prod_wave7_FAST_vision_256k.json

# the eight objectively graded battery tasks (needs `requests`)
python3 benchmarks/quality_battery.py --base-url http://127.0.0.1:11434 \
    --model qwen4-gsq-256k --out-json prod_wave7_FAST_quality_battery.json

# the real picture gate: builds the 400x200 card in memory, grades red / blue / 3060
python3 benchmarks/vision_gate.py --base-url http://127.0.0.1:11434 \
    --model qwen4-gsq-256k --out live_FAST_vision_gate.json

# no endpoint needed: prove the harness's own references are satisfiable
python3 benchmarks/wave7_shootout.py --self-check
python3 benchmarks/quality_battery.py --self-check
```

#### What changed in production

| Thing | Value |
|---|---|
| 256k profile `cmd` | `--parallel 2` → **`--parallel 1`**, `--profile compact-128k` → **`compact-256k-dflash2.container.json`** |
| 256k profile `env` | `STRATA_NV_Q4_EXACT` **removed**; `STRATA_INSTALL_DIR=/tmp/strata-install` and `LD_LIBRARY_PATH=/opt/llama/strata-wave7:/opt/llama/strata-v0.2.29-kvfix` **added**; `STRATA_NV_Q4=1` kept; see [`config/llama-swap.yaml`](../config/llama-swap.yaml) |
| 256k profile aliases | `+ qwen4-gsq-256k, qwen4-256k, qwen4-wave7` |
| `compact-256k-dflash2.container.json` | `--max-ctx 262144`, `--kv q4_0`, `--vision … --vision-reserve-mib 768`, `--ram-reserve-mib 8192`, `drafting: dflash2` (`q4_0-selq4`), `--spec 6 --draft-conf 0.60`; mirrored as [`config/strata-compact-256k-dflash2.json`](../config/strata-compact-256k-dflash2.json) |
| Live 256k profile | ready, 1 slot × 262144, `ttl: 0`, **95.7 %** experts (7884/8189), 104.6 tok/s @ 2k, 76.3 @ 117k, 57.4 @ 235k, 295 MiB free, draft acceptance 0.65, 0 Xid |
| `qwen4-gsq-1m` | `llama-cpp-wave7-sm86-znver4` (13212) + `LLAMA_QWEN4_PLE_CACHE=1`, CUDA 12 from `strata-v0.2.29-kvfix`; `ttl: 300` unchanged |
| `skynet-keepalive.timer` | unchanged (user unit, every 5 min, reloads only when nothing is loaded) |
| Primary model name (promoted later on 2026-12-12) | `qwen4-gsq-128k` → **`qwen4-gsq-256k`**; `hooks.on_startup.preload` and the `skynet-keepalive.sh` reload target follow it, and the alias set becomes `qwen4-256k`, `qwen4-strata-256k`, `qwen4-wave7`, **`qwen4-gsq-128k`** (compat), `qwen4-128k`, `qwen4-strata-128k`, `qwen4-gsq-rco-128k` |

The run config mirror, `config/strata-compact-256k-dflash2.json`, differs from the live file in one
key: `exe`, kept in the portable `component:strata-q4-lite/strata-q4-lite` form instead of the host's
absolute `/opt/llama/strata-wave7/strata-q4-lite`.

### 9.13 Temperature × reasoning effort (2026-12-12) — flat at 2k, a cap artefact, and the forced-`</think>` double prefill

Everything in §9.12 was measured at `temp 0.0`, which is the right way to compare configurations but
not the way the model is actually used. This section is the same live profile taking real traffic:
nine cells of `temperature × reasoning_effort` on a 2k prompt and a 16k prompt, then three isolation
runs to find what the matrix could not separate.

Method: one discarded warm-up, then every call matched to **its own engine record** by diffing
request ids on `/upstream/qwen4-gsq-256k/metrics` before and after the call. Decode, draft
acceptance and `prompt_ms` in the tables below are therefore the engine's numbers, not the client's;
the `client` column is `(completion_tokens - 1) / (end - ttft)` and is shown so the two can be
compared. The 2k prompt is a realistic payments-service design request (1,748 tokens); the 16k prompt
is the same request preceded by a full module-by-module repository listing (17,206 tokens). No config
change, no `llama-swap` restart, nothing unloaded.

#### The nine cells

All cells `max_tokens = 1024`. `thinking` is `completion_tokens_details.reasoning_tokens`.

| # | `temperature` | `top_p` | `reasoning_effort` | Prompt tok | Decode (engine) | Decode (client) | Draft accept | Thinking tok | Answer tok | `prompt_ms` | Wall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **0.0** | 1.0 | `none` | 1,749 | **66.9** | 66.8 | **34.6 %** | 0 | 1024 | **1,724** | 17.04 s |
| 2 | 0.0 | 1.0 | `low` | 1,748 | 59.6 | 53.7 | 28.5 % | 529 | 495 | 3,708 | 20.64 s |
| 3 | 0.0 | 1.0 | `high` | 1,748 | 61.7 | 55.4 | 29.8 % | 529 | 495 | 3,719 | 20.06 s |
| 4 | **0.6** | 0.95 | `low` | 1,748 | 57.7 | 58.0 | 16.4 % | 529 | 495 | **1,781** | 19.25 s |
| 5 | 0.6 | 0.95 | `high` | 1,748 | 59.4 | 53.6 | 17.2 % | 529 | 495 | 3,735 | 20.70 s |
| 6 | **1.0** | 0.95 | `none` | 1,749 | 60.0 | 60.0 | 19.0 % | 0 | 1024 | **1,614** | 18.67 s |
| 7 | 1.0 | 0.95 | `low` | 1,748 | 57.9 | 52.3 | 16.6 % | 529 | 495 | 3,735 | 21.17 s |
| 8 | 1.0 | 0.95 | `high` | 1,748 | 56.6 | 56.9 | 15.7 % | 529 | 495 | **1,784** | 19.60 s |
| 9 | 1.0 | 0.95 | `high` | **17,206** | **58.6** | 28.9 | 17.5 % | 529 | 495 | **36,041** | 53.29 s |

Three things are visible in that table and one thing is deliberately hidden by it.

**Temperature is worth more than effort at 2k.** Dropping `temp 0.0 → 1.0` costs 6.9 tok/s of engine
decode (66.9 → 60.0) and **15.6 points of draft acceptance** (34.6 % → 19.0 %) on the effort-`none`
cells, which is the cleanest A/B in the matrix: same prompt, same answer length, only the sampler
changed. DFlash2 proposes tokens from the model's own greedy continuation, so a sampled request that
would have produced a different token gets its draft rejected — the expected cost, quantified. It is
also why the 2k rungs in §9.12 (temp 0.0) sit above every sampled number in the wild.

**Every thinking cell reports 529 reasoning tokens regardless of level.** That is not the model
refusing to differentiate `low` from `high`; it is `ANSWER_RESERVE_MIN` binding. Strata's answer-room
rule (the engine's `serve/server.py`, with `ANSWER_ROOM_MIN_CAP` / `ANSWER_RESERVE_MIN` defined in
`serve/server_parts/base.py`) computes, for any thinking request that arrives without an explicit
budget and with `max_tokens ≥ ANSWER_ROOM_MIN_CAP = 1024`:

```
reserve = min(max(ANSWER_RESERVE_MIN=512, max_new // 4), max_new // 2)
budget  = max_new - reserve
```

| `max_tokens` | `reserve` | Thinking ceiling | Observed thinking | Ceiling + 17 wrap-up |
|---|---|---|---|---|
| 1,024 | 512 | 512 | **529** | 529 |
| 2,048 | 512 | 1,536 | **1,553** | 1,553 |
| 4,096 | 1,024 | 3,072 | **3,089** (high) | 3,089 |
| 32,768 | 8,192 | 24,576 | never reached | — |

The `+17` is the wrap-up the engine appends when it closes the block: a short closing sentence, then
`</think>`, then the answer. Every capped cell in every run in this wave landed on exactly ceiling +
17, which is the sign that the mechanism is not a coincidence. A per-request
`reasoning_budget_tokens` does **not** lift it: the clamp in the engine's `_run` computes from
`max_new - reserve` too, so both paths land on the same number (verified — three levels, budget 8192,
identical 529). At `max_tokens = 1024` the effort knob is therefore unobservable, and cells 2–8 are
all the same cell.

**What `effort` actually does, once the cap stops binding.** At `max_tokens = 2048` (ceiling 1,536)
every thinking level is still pinned at 1,553 — nothing new. At **`max_tokens = 4096`** (ceiling
3,072) on a deliberately light prompt, the levels finally separate because `low` can stop on its own
and does:

| `max_tokens = 4096` light prompt (74 tok) | Thinking tok | Answer tok | Decode | Draft accept | Wall | `finish` |
|---|---|---|---|---|---|---|
| `effort = low` | **515** | 620 | 64.4 | 20.8 % | 17.8 s | **`stop`** (self-terminated) |
| `effort = high` | **3,089** | 597 | **82.2** | **33.4 %** | 47.7 s | `stop` (after the 3,072 close) |

So `effort` is a real lever with a 6.0× spread in thinking length — it is just invisible whenever
`max_tokens` is tight, which is exactly the regime the matrix measured. And the decode number is
counter-intuitive and worth stating plainly: **the longer-thinking arm is 28 % faster** (82.2 vs
64.4 tok/s) because a longer block of prose-shaped reasoning is far more draftable than a short
answer (33.4 % accept against 20.8 %). Reasoning does not cost throughput here; under DFlash2 it can
pay for itself.

**The real workload.** The same profile in a live `pi` agent session over 16,783 prompt tokens,
`thinkingLevel: medium`, tools wired:

| Real Pi agentic session | Value |
|---|---|
| Output tokens | **1,360** (543 reasoning) |
| Prompt tokens | 16,783 |
| Decode | **69.1 tok/s** |
| Draft acceptance | **26.1 %** |
| Wall | 36.2 s |

That is the number to quote for agent use: **~69 tok/s on a 1,360-token agentic turn**, between the
greedy 2k peak and the sampled matrix floor, because an agent turn mixes both.

#### The forced-`</think>` double prefill — the one real bug found here

Look at `prompt_ms` again: cells 1 and 6 (effort `none`) read 1,724 and 1,614 ms, the cost of reading
1,748 tokens at ~1,060 tok/s. Cells 2, 3, 5 and 7 read **3,708–3,735 ms** for the same prompt. Cells
4 and 8 happen not to. That is not noise — it is a **second full prefill pass over the entire
context**, and cell 9 shows what it costs at length:

* Cell 9, 16k prompt: `ttft = 17.9 s` (first pass, correct at 1,041 tok/s for 17,206 tokens), and the
  engine's `prompt_ms` for the same request is **36,041 ms**. The difference is a second pass over
  17,206 + 512 tokens — **+18.1 s of pure prefill on a 16k request.**
* The arithmetic closes exactly: 17.9 s first pass + 8.7 s for 512 thinking tokens at 58.6 tok/s
  + 18.1 s re-prefill + 8.7 s for the remaining 512 tokens = **53.3 s**, which is the reported wall
  time to the tenth of a second.
* It also explains the one number in the matrix that looks broken: cell 9's *client* decode reads
  **28.9 tok/s** while the engine says 58.6. The client formula cannot see the stall, because the
  re-prefill happens mid-stream, after the thinking block is closed. The engine number is the true
  decode rate; the client number is the truth about what a user waits for.

The cause is the mechanism above. When Strata closes thinking early to reserve the answer, it cannot
patch a sampler mid-stream — it re-reads the conversation with the wrap-up appended, and that is a
fresh prefill of the whole context. At 2k it costs ~2 s and nobody notices. At 16k it costs 18 s, and
at 235k it would cost minutes.

**The fix is to not set `max_tokens` too tight.** `max_completion_tokens = 32768` puts the reserve at
8,192 and the thinking ceiling at 24,576, which no honest turn on this model reaches — the close never
fires, there is exactly one prefill, and the client and engine decode numbers agree again. For any
client that sets a tight `max_tokens` to bound cost, this is the trap: a small `max_tokens` does not
just truncate the reply, it **doubles the prefill** on long prompts and can turn a 36 s request into
54 s. Agents on this profile should send `max_completion_tokens: 32768` and bound cost with the
prompt, not with the answer.

#### Reproducing it

```bash
# the nine cells (needs the engine metrics endpoint for engine-side numbers)
python3 /tmp/temp_effort_matrix.py

# 4096-token isolation: does effort shorten thinking when no cap binds?
python3 /tmp/temp_effort_supp3.py
```

The harness is a read-only probe: it holds no config, restarts nothing and leaves the profile
resident.

---

### 9.14 Head-to-head against a 128 GiB unified-memory Strix Halo (`bosgame/qwen38-halogen`)

The natural objection to a $250 12 GB card is that a 128 GiB unified-memory APU box simply holds a
bigger model and does not have to make any of the trades this repo is about. That objection deserves
a number rather than a shrug, so the same harnesses — `wave7_shootout.py`, `quality_battery.py`,
unmodified — were pointed at **`bosgame/qwen38-halogen`** on the LAN and at the live
`skynet/qwen4-gsq-256k`, from the same client, with an extra `max_tokens = 1024` arm so both models
answer at the same length.

**The exact model under test on this side**, because an earlier summary of this run described it
wrongly and the correction matters: the live `skynet/qwen4-gsq-256k` is
**`Qwen4-35B-A3B-Compact.strata`** plus **`Qwen4-35B-A3B-PLE-Q4.gguf`** — the PLE table is
**`IQ4_NL`, 10.73 GiB** (11,520,226,288 bytes, GGUF `general.name = "Qwen4-35B-A3B PLE (IQ4_NL)"`),
*not* the 38.15 GiB BF16 n-gram table the older sections of this file were measured with, and not a
GSQ-RCO/BF16-PLE combination. Expert placement from the live engine's own line: **9,106 of 10,240
experts resident in VRAM = 88.9 % by count, ~90 % by bytes** (`host_experts: 1134`).
§9.12's **95.7 %** is the startup planner's own accounting of the expert *byte pool* it placed
(7884 of 8189 MiB) and uses a different denominator; both figures are real, they answer different
questions, and the request-time engine line is the one to quote for routed experts.

#### The two machines

| | `skynet/qwen4-gsq-256k` | `bosgame/qwen38-halogen` |
|---|---|---|
| Inference | RTX 3060 12 GB (sm_86), 8-vCPU Zen 4 KVM guest | Strix Halo-class APU, 32 CPU threads, integrated `amdgpu` |
| Memory | **12 GB GDDR6** — 12.4 GB (11.5 GiB) resident of 12.9 GB (12,288 MiB), **459 MiB free** | **128 GiB unified** — **47.3 GB** (44.1 GiB) resident of 133.6 GB while the model is loaded |
| Model | `Qwen4-35B-A3B-Compact.strata` + `PLE-Q4` (`IQ4_NL`, 10.73 GiB), 9,106/10,240 experts in VRAM | `halogen-qwen3.8-flash-next` (engine 0.21.0), one packed file |
| Context | **262,144**, 1 slot, `--parallel 1` | **262,144**, 1 slot, KV pool 1,048,576 positions, `max_output_tokens` 16,384 |
| Drafting | **DFlash2**, `q4_0-selq4`, `--spec 6 --draft-conf 0.60`, ~65 % accept | **MTP** drafter, 77.2 % historical accept (816,055/1,056,899) |
| Idle-loaded power | **~10.7 W** (GPU) | **85.9 W** (iGPU), `sclk` 2,287 MHz |
| Machine cost class | **~$250 GPU build** | 128 GiB unified-memory APU box |
| Both loaded, no swap | yes — nothing was unloaded on either side for this run | yes |

Both models were already resident when the run started and both stayed resident. No configuration on
either machine was modified.

#### Live speed, 1,024-token arm, same client

Decode is `(completion_tokens - 1) / (end - ttft)`. These are the **direct** arms (no gateway hop);
the gateway arms agree within noise, so the hop is not a factor.

**`temp = 0.0`**

| Rung | Prompt tok (skynet / bosgame) | `skynet` | `bosgame` | Ratio |
|---|---|---|---|---|
| 2k prose | 1,936 / 1,966 | **106.3** | 52.3 | **2.03× skynet** |
| 4k code edit | 3,674 / 3,703 | 66.8 | **122.2** | **1.83× bosgame** |
| 16k | 15,394 / 15,424 | **86.0** | 51.8 | **1.66× skynet** |
| Prefill | — | 1,042 | **1,960** | **1.88× bosgame** |

**`temp = 1.0`, `top_p 0.95`**

| Rung | `skynet` | `bosgame` | Ratio |
|---|---|---|---|
| 2k prose | **93.7** | 59.2 | **1.58× skynet** |
| 4k code edit | 65.8 | **97.3** | 1.48× bosgame |
| 16k | **76.2** | 47.9 | **1.59× skynet** |

Read that honestly, because the shape is more interesting than the totals:

* **On prose, the 3060 wins by 1.6–2.0×.** Not a rounding error: `106.3` against `52.3` at 2k, and
  still `86.0` against `51.8` at 16k. The reason is not magic, it is §9.12 — DFlash2 with 65 %
  acceptance and 88.9 % of experts on a 360 GB/s card beats a wide iGPU whose decode path is
  bandwidth-served from LPDDR5X. The 3060 does in 1 second what the APU box does in 2.
* **On the 4k code edit, Bosgame wins by 1.8× — and that row is a drafting artefact, not a
  capability gap.** Its MTP drafter hits **96.4 % acceptance** on a code-edit continuation (0.964),
  the single best drafting number in this comparison; skynet's DFlash2 hits 54.9 % on the same
  task, the same weak rung §9.12 already called out. Bosgame's own 2k and 16k prose rows sit at
  51–52 tok/s precisely because those replies stop at ~55 tokens while the code row runs to 1,024.
  Length-sensitive drafting, on both machines.
* **Prefill is Bosgame's, cleanly, 1.88×** — 1,960 against 1,042 tok/s, i.e. 7.9 s against 14.8 s of
  TTFT on the same 15.4k prompt. This is the one axis where the 128 GiB box has no trade to make:
  32 threads of prefill and no 12 GB ceiling.
* **Sampling costs Bosgame less than it costs this card.** `temp 0.0 → 1.0` moves skynet 106.3 →
  93.7 (−12 %) but Bosgame 52.3 → 59.2 (+13 %, its prose rows getting longer), so the sampled gap is
  the narrower one. Its acceptance barely moves under sampling because its drafter is not a greedy
  clone.

#### Objective quality, same harnesses

| Gate | `skynet/qwen4-gsq-256k` | `bosgame/qwen38-halogen` |
|---|---|---|
| Coding `pass@1` (6 hidden-test tasks) | **5/6** | **6/6** |
| Hard quality battery (8 graded tasks) | **7/8** | **8/8** |
| Tool-calling S2 contract | **4/4** | **4/4** |
| **Total** | **16/18 = 88.9 %** | **18/18 = 100 %** |

The two misses on this side are the two §9.12 already documented, and both are exact-answer failures,
not style: `glob_matcher` matched `*.py` against `main.pyc` (2 of 13 checks), and the combinatorics
task returned no integer at all where 6252 was expected. Bosgame got both right — it solved
`6252` and passed `glob_matcher` 13/13. On tool calling the two are indistinguishable: both pass
non-stream calls, streamed delta reassembly, `tool` role round-trip and `json_schema`.

One asymmetry that flatters nobody and should be stated: **Bosgame emits reasoning by default and it
cannot be switched off through the gateway** (only `reasoning=true` is advertised; there is no
`reasoning_efforts` list), so its quality numbers are bought with thinking tokens this side did not
spend. Matching thinking on this side would move the totals and the timings together.

#### The verdict

**Where a $250 RTX 3060 replaces a 128 GiB APU box:** single-stream prose. Anything whose reply is
100–1,000 tokens of text at 2k–16k of context is **1.6–2.0× faster here** (106.3 vs 52.3 at 2k,
86.0 vs 51.8 at 16k, 93.7 vs 59.2 and 76.2 vs 47.9 sampled), at **12.4 GB of VRAM against 47.3 GB of
RAM**, and at **10.7 W against 85.9 W** on the wall. For a chat, a summariser, a code reviewer or an
agent on ordinary turns, the cheap card is not the compromise — it is the faster machine.

**Where Bosgame remains in another league, and it is not close:** long-prompt ingestion and
long-generation code edits. **1,960 vs 1,042 tok/s of prefill** means a 128k repository read is
~65 s there against ~123 s here, and that gap decides whether a large-repo agent loop is usable at
all. On a 1,024-token code edit it also decodes **122.2 vs 66.8 tok/s** because its drafter accepts
96 % where this one accepts 55 %. Add **18/18 against 16/18** on the objective gates, 128 GiB that
holds the whole model resident with a 1M-token KV pool without a placement decision, and the honest
summary is that the 128 GiB box is the better *machine* and the 3060 is the better *prose decoder per
dollar*.

What this repo claims and what this comparison leaves standing are the same thing: a 12 GB card holds
a 35B-A3B model at 256k context, with real vision, real tool calling, DFlash2 and 57.4 tok/s at 235k
tokens, for about $250 of hardware. It does not claim to beat a 128 GiB APU box everywhere. It claims
to be within 1.8× of one on every axis measured here while costing a fraction of it — and to be
**faster** on the axis most requests actually use.

<a id="915"></a>

### 9.15 Wave 8.1 (2026-12-12) — lossless sampled speculative decoding, honest accept telemetry, native `hold`/`RESUME` (arm A3 live)

Wave 8 asked whether a drafter can help at `temp > 0`, where a greedy-clone drafter stops predicting
the sampler's own draws. Wave 8.1 answers yes, and does it with the **exact** acceptance rule rather
than a heuristic: on the sampled path the proposals are drawn from a top-16 proposal distribution `q`
and accepted with `min(1, p/q)` (Leviathan/Chen), so the text the model emits still follows `p`. Three
things had to be true for that to be shippable, and this section is organised around them — the rule is
proven exactly on the host, the speedup is measured against a switch-off control on the *same* binary,
and the accept *percentage* is finally measured against a real denominator instead of the one Strata's
stock counter invented.

Engine `strata-wave81/strata-q4-lite`: 130,467,952 B, `--version` **0.1.78**,
`--features vision=1 mtp=1 loop=1 parallel=1 serve=1 dflash2=1`, built from `Niko1221/Strata`
**`7db50583`** + [`patches/strata-wave81.patch`](../patches/strata-wave81.patch) (7 files,
**+703/−122**, `sha256 ce0e8dfe…`; **8 files / +714/−124**, `sha256 7a4e6d87…` once
[§9.16](#916) added the elastic-KV hunks), `nvcc 12.4.131`, `-DQ4LITE_CUDA_ARCH=86 -DQ4LITE_BW_Q4=ON`.
The patch applies clean to `7db50583` (`git apply --check`, 7 files then, 8 now, **0 modified**
afterwards) and the
arithmetic harness [`tests/test_sampled_spec_pq.cpp`](../tests/test_sampled_spec_pq.cpp) builds with
plain `g++ -O2 -std=c++20` — the exactness proof needs no engine build and no GPU.

#### What changed, and what was deliberately kept

| Knob | Wave 7 (deployed) | **Wave 8.1 A3 (deployed)** | Why |
|---|---|---|---|
| Sampled-path proposals | none (neural only) | **suffix index at ctx ≥ 6 + top-16 PQ** | the only thing that pays at `temp 1.0` |
| Acceptance rule | — | **exact `min(1, p/q)`**, selector-scored `q` | lossless: output still follows `p` |
| Prefill | default chunk | **`--chunk 512`** | +14–21 % prefill, see below |
| Thinking budget | server-side re-prefill | **native engine `hold=N:ID` + `RESUME`** | a wrap-up stops costing a second 16k read |
| Accept telemetry | `rounds × (N_max − 1)` | **real `actual_drafted`, per source** | the old denominator was 3–4× too large |
| `STRATA_BW_Q4_DF2_CHAIN` | unset (chain on) | **`0`**, one block | one round, no 7-token chain |
| `STRATA_Q4_SPEC_GPU` | unset | **`0`**, host sampler | bit-exact reference for the proof |
| Engine build | `strata-wave7` (0.1.78, `7db50583`) | **`strata-wave81`** (0.1.78, `7db50583` + patch) | the fixes below |
| `STRATA_NV_Q4` (FAST) | `1` | **`1`** (unchanged) | still the right trade on sm_86 (§9.12) |
| `--max-ctx`, `--kv`, reserves, slots | 262144, `q4_0`, 768 / 8192, 1 | **unchanged** | wave 7 sizing was not the problem |

The wave-7 profile is intact on the host as a rollback (`strata-wave7/strata-q4-lite`,
`0c101a4c…`, plus the unpatched control); the cutover is one `cmd:` line and the six sampled-path
variables, both noted in [`config/llama-swap.yaml`](../config/llama-swap.yaml).

#### The A/B matrix — `A3` wins, and nothing regresses

Same binary, `llama-swap` stopped, one client harness, the six probes reused verbatim from the Wave 8
Stage 2B set, decode engine-timed. `A0` is every switch off (i.e. wave-7 *behaviour* on the new
binary), `A1` PQ only, `A2` suffix at `ctx ≥ 6` with the raw proposal distribution, `A3` suffix plus a
selector-scored `q` — the arm that shipped. `s3` is a 4k code refactor at `temp 1.0`, the probe this
wave exists for.

| arm | s1 prose t0 | s2 code t0 | **s3 code `t1.0`** | s4 agent `t0.6` | s5 agent `t1.0` | s6 16k `t1.0` | probe-mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A0** control | 78.9 | 137.0 | 118.8 ±7.8 (n4) | 67.9 | 64.1 ±0.8 (n4) | 66.1 | **88.8** |
| **A1** PQ only | 79.5 | 135.4 | 121.0 ±9.8 (n4) | 68.3 | **67.5 ±1.3** (n4) | 67.3 | **89.8** |
| **A2** suffix + raw `q` | 79.2 | 134.7 | **147.7 ±17.9** (n4) | 65.9 | 66.7 ±1.1 (n4) | 62.7 | **92.8** |
| **A3** suffix + selector `q` | 80.2 | 134.3 | 144.6 ±8.9 (n4) | **70.2** | 65.4 ±1.7 (n4) | **66.4** | **93.5** |

* **`s3` is the win: 118.8 → 144.6 tok/s, +21.7 %** (`A2` reaches 147.7, +24.3 %, at the cost below).
  Through the live gateway the same probe measures **130.3–144.2 tok/s** over four reps (mean ≈137),
  so the A/B gain survives the proxy. `pq_active = 1` on every one of those runs and **635–660 of the
  ~820 accepted drafts per request come from the suffix index**, which is the mechanism, not a
  correlation.
* **`A3` is the only arm that is at or above control on five of six probes**, and it is the best arm on
  `s4` (70.2) and `s6` (66.4) — the two probes where suffix-only (`A2`) *regresses* flow text by
  3 % and 5 %. PQ is what makes the suffix layer safe: it lifts `s5` acceptance **67.2 → 73.5 %**
  (`A0 → A1`) instead of letting the suffix dilute it.
* **Zero regressions.** The one cell below control is `s2` (134.3 vs 137.0, −2.0 %), and it is noise
  rather than a switch effect: `s2` offers and accepts a **bit-identical draft stream in all four arms**
  (`930/833`), because the sampled switches live inside `decode_sampled` and never touch the greedy
  path. `s1` behaves the same way (`85/40` everywhere).
* **`A2` vs `A3` is the interesting trade and it is small.** `A2` is +2.1 % on `s3` and loses 3.7 % on
  `s4` and 5.6 % on `s6`. `A3` was shipped because agent traffic at `temp 0.6–1.0` with thinking on is
  most of what this gateway actually serves; if only sampled *code* matters, `A2` is defensible.

#### `--chunk 512`: prefill 1,221–1,298 tok/s

Prefill is measured on the same 2k/4k probes and on the live Stage D smoke:

| probe set | prefill tok/s | against wave 7 |
|---|---:|---|
| A3 arm, `s1` 2k | 1,298.0 | +21.4 % |
| A3 arm, `s2`/`s3` 4k | 1,231.0–1,257.8 (1,250 ±13 on `s3`) | +15.2 – +17.7 % |
| live `s3` through `llama-swap` | 1,221.4–1,268.0 | +14.2 – +18.6 % |
| peak anywhere in the A/B | 1,302.6 | +21.9 % |

Wave 7's reference on this card is **1,068.9 tok/s** of engine prefill, so the band is **+14 to +21 %**
and the code probe specifically is **+17 %**. Prefill is otherwise untouched by the sampled switches —
identical across `A0`–`A3` within each probe, as expected, since they live in decode.

**The cost of the bigger chunk is expert placement, and it is the one number in this section that moved
the wrong way.** The live process reports `vram_experts` **8794 MiB** against `host_experts`
**1446 MiB** (219 of 255 ranks on the card), i.e. **85.9 %** of the expert bytes resident, where wave 7
reported **95.7 %** (7884 of 8189). A 512-token chunk needs a larger activation workspace and it comes
out of the expert pool; the +17 % prefill is what that buys. The card therefore idles at **217 MiB**
free with a 4k code context resident, not the ~295 MiB wave 7 left. Nothing on the gates changed —
`Xid 0`, vision PASS, battery 7/8 — but a reader should not carry 95.7 % forward as if wave 8.1 kept it.

#### Native `hold=N:ID` and `RESUME`: the wrap-up stops re-reading the prompt

Wave 7 bought its thinking budget with a server-side second pass: when the budget ran out the control
re-rendered the conversation and paid a **second full prefill**. Wave 8.1 moves the budget into the
engine — `GEN <n> hold=<budget>:<stop-token>` — so the wrap-up continues from resident state.

On the engine's own protocol (`engine_hold.py`, same binary, same argv/env, a 16,384-token prompt):

| leg | `prompt_ms` | prefill chunks | `reused` |
|---|---:|---:|---:|
| 1 — full 16k read | **14,035.8** | 32 | 0 |
| 2 — wrap-up, `RESUME` | **112.0** | **1** | **16,447** |

That is **0.8 %** of the original prompt cost, and since the same 16,460-token prompt re-prefilled from
scratch costs 12,399.8 ms, one wrap-up now saves **≈12.3 s** (measured, not estimated). End to end
through the control on a 15,353-token prompt, both legs together report `prompt_ms` 12,243.6 where a
second 16k read would have made it ≈24.5 s.

Live through `llama-swap`, with thinking off so the resident state is an exact prefix of the
continuation:

| leg | prompt tokens | read again | `reused` | tokens | elapsed |
|---|---:|---:|---:|---:|---:|
| 1 — fresh 17,536-token prompt | 17,536 | 17,536 | 0 | 122 | **15.3 s** |
| 2 — same conversation + follow-up | 17,834 | **176** | **17,658** | 98 | **1.4 s** |

`totals.reused` delta **17,658**, i.e. a genuine `RESUME 17658`: **15.3 s → 1.4 s, ≈13.9 s saved,
10.9× on the same 17.8k context**, and the post-`RESUME` text is coherent (`finish: stop`, no garble).
With thinking *on* the resident state carries reasoning tokens a re-rendered conversation never sends
back, so `common < fed` and the engine correctly re-reads — that is why the budget path is measured
with thinking off.

#### Honest acceptance telemetry, and why `temp 1.0` used to look like 16–26 %

Strata's stock counter divides accepted drafts by `rounds × (N_max − 1)` — it assumes every round
offers a full 6-token tree. The suffix path proposes one-token continuations in many rounds, so that
denominator is inflated 3–4× and the *Wave 8 Stage 2B scoreboard printed 16–26 % acceptance on every
`temp 1.0` probe* while the decoder was in fact accepting most of what it offered. Wave 8.1 reports the
real denominator (`actual_drafted`) per request and per source:

| arm | probe | drafted | accepted | **real accept** | neural | suffix | pq rounds |
|---|---|---:|---:|---:|---:|---:|---:|
| A0 | `s3` | 870 ±12 | 792 ±18 | 91.1 ±2.0 % | 791.8 | 0 | 0 |
| A3 | `s3` | 882 ±17 | 819 ±13 | **92.8 ±2.6 %** | 159.5 | **659.2** | 68.8 |
| A2 | `s3` | 874 ±13 | 823 ±24 | **94.1 ±3.4 %** | 187.5 | **635.2** | 70.0 |
| A0 | `s5` | 1538 ±30 | 1033 ±13 | 67.2 ±1.3 % | 1032.8 | 0 | 0 |
| A1 | `s5` | 1487 ±11 | 1094 ±21 | **73.5 ±1.7 %** | 1093.8 | 0 | 933.2 |
| A3 | `s5` | 1574 ±18 | 1062 ±32 | 67.5 ±1.4 % | 1005.5 | 56.5 | 929.0 |

So `s3` sits at **90.3–94.1 %** across the A/B and the live smoke (four live reps: 91.4, 92.5, 90.3,
93.3 %), and `s5` at **67.2 → 73.5 %** when PQ is on. The old 16–26 % was never a decoder property; it
was a denominator. Two consequences worth keeping: the live process reports per-source counters
(`accepted_neural` / `accepted_suffix` / `accepted_mixed`, `suffix_rounds`, `pq_rounds`, `pq_active`),
and any acceptance number quoted from a pre-8.1 build is not comparable to these.

#### Verification gates (105/105 on the day, 113 now, and the one regression that was fixed)

| gate | Wave 7 production | **Wave 8.1 A3** |
|---|---|---|
| C++ exactness + edge-case harness | — | **105 checks, 0 failed** (113 after [§9.16](#916)'s section 13) |
| needle 100k / 200k | pass / pass | **pass (98,152 tok) / pass (197,022 tok)** |
| coding `pass@1` | 5/6 (`glob_matcher`) | **5/6** — `glob_matcher`, same `'*.py' vs 'main.py'` case |
| tool calling (S2 contract) | 4/4 | **4/4** (non-stream, streamed, `tool` round-trip, `json_schema`) |
| hard battery | 7/8 (`1_combinatorics`) | **7/8 — exact parity** (`6396` vs `6252`) |
| `6_logic_deduction` @ 3500 | pass | **3/3 pass**, `finish: stop` at **3470**, parsed `ACD` |
| vision 400×200 PNG | pass | **pass**, Red/Blue/3060 |
| `Xid` / OOM | 0 | **0 / 0** |

* The harness now carries sections 7–12 for wave 8.1: the **multi-row conditional target at `N = 6`**
  (rejection at every depth 0..5 plus the bonus token), the `top_k` sweep under tight penalties, the
  **`PQ_SEL` stable sort** fed unsorted scores *and* a NaN row the sort must never see, the NaN /
  out-of-range fallback to a point mass on both sides, the **hold state machine** (`N = 1`, mid-window,
  the model's own token, EOS, STOP, the `hold_n == hard` tie) and the P0 emit contract. The exact-law
  check lands at **TV = 9.8e-17 to 1.3e-16** across the six sampling configurations, i.e. zero-variance
  agreement with `p`, not a Monte Carlo approximation. The harness builds and passes locally as shipped
  (`g++ -O2 -std=c++20`, **105 checks, 0 failed**; 113 with [§9.16](#916)'s elastic-KV section 13).
* **Vision, including the honest caveat:** on a fresh engine the 400×200 card is encoded on the **GPU
  in 1.70 s** with **337 MiB** minimum free (3.9 s wall). After a 17.5k `RESUME` context, the elastic
  KV has grown into the expert pool and the same call falls back to the **CPU encoder**
  (`cudaMalloc (vision weights): out of memory`) — it still answers `Red / Blue / 3060` in 5.3 s, so a
  picture after a long context is correct but not GPU-encoded. `--vision-reserve-mib 768` is a floor,
  not a guarantee, once the KV has eaten the headroom.
* **The regression, and its fix.** Stage B shipped a real miss: with `hold` advertised,
  `6_logic_deduction` failed 2/2 at `done: 3500 … length` where the same engine with the *unpatched*
  control passed `done: 3387 … stop`, and disabling `answer_room` also passed. Attribution: the
  wrap-up leg was armed with `max(1, budget − len(out))`, so a **fully spent** budget invented one
  token instead of sending no key, the engine took that 1-token cut, and the server spent a second
  wrap-up round that ran to the cap. Stage D fixed it (only arm the key while the remainder is
  positive) plus three audit findings: **Fix C**, an early `break` in the wide 64/32 window that
  abandoned speculation for up to 63 tokens of a request; **Fix A**, stale `ingest_taps` in the plain
  tail, replaced by explicit ring coverage `[df2_lo, df2_hi)` and an epoch bump on mismatch; **Fix B**,
  dead single-token suffix writes. After those: `6_logic` **3/3 pass** with a battery identical to
  wave 7's, and post-`RESUME` text 100 % coherent, so the 4096-token escalation was not needed.

#### Methodological disclosures

Four things this repo should say out loud rather than let a reader infer:

1. **`104.6 tok/s` is a greedy number at a short prompt with the whole window allocated.** It is
   `temp 0.0` decode at **1,928 input tokens** with **262,144** configured; the same profile at
   **234,844 input tokens** decodes **57.41 tok/s** with a **250.14 s** TTFT. Quote the rung and the
   temperature with the number, or it is not a measurement of anything a user will see.
2. **The context ladder's prompts are synthetic.** They are generated archive-record text
   (`Record 41 of the manifest archive lists …`, [`benchmarks/wave7_shootout.py`](wave7_shootout.py)),
   which is exactly right for prefill/decode versus context length and useless for judging prose
   quality. Prose judgement rests on the graded harnesses, not on the ladder.
3. **The WikiText-2 PPL rows compare GGUFs, not the served artifact.** `6.18 ± 0.18` (GSQ-RCO
   IQ3_XXS) against `13.66 ± 0.47` (REAP-128, true 4-bit) are two GGUF files under `llama.cpp`
   `perplexity`, `n_ctx 512`. The deployed 256k profile serves **`Compact.strata`**. The comparison is
   valid for "pruning costs capacity that bits do not buy back" and it is **not** a PPL of the served
   bytes.
4. **§9.14's prose rows are length-sensitive, on both boxes.** Bosgame's prose replies stop at **~55
   tokens** while its code row runs to 1,024, and drafting is length-sensitive, so those cells compare
   drafting setups as much as machines. The 6/6-vs-5/6 and 8/8-vs-7/8 quality split stands on its own;
   the prose multiplier is the number to treat carefully.

#### Reproducing this section

`driver.py`, `bench.py`, `hold_proof.py`, `engine_hold.py`, `agg.py` and `final_gate.sh` on the
reference host, with arm specs `arms_ab1/2.json`, `arms_hold.json`, `arms_gate2.json`; raw results
`W81-A{0,1,2,3}{,b}.json`, `W81-HOLD-engine.json`, `W81-A3-gate_*`, `W81-D_prod_*`. The two artifacts
that matter for a rebuild are in this repo: the patch
([`patches/strata-wave81.patch`](../patches/strata-wave81.patch), applies to `7db50583`) and the
exactness harness ([`tests/test_sampled_spec_pq.cpp`](../tests/test_sampled_spec_pq.cpp),
`g++ -O2 -std=c++20`, 105 checks at the time, **113** after [§9.16](#916), no GPU).

<a id="916"></a>

### 9.16 Wave 8.2 (2026-12-12) — an upstream elastic-KV crash fix, and 100 % real Pi CLI benchmarks

Wave 8.1 measured well on synthetic harnesses and then crashed in production. This section is two
halves: the bug that did it — in upstream `engine/src/q4lite/q4_kv_elastic.cu`, two lines, and it
takes 10 of 44 real requests down — and a benchmark suite that stops inventing prompts and drives a
real agent CLI (`Pi`) against the live endpoint instead. The second half is the point of the first:
the synthetic ladder never crossed a 2 MiB KV boundary because it never ran long enough with enough
distinct request sizes, and a real agent does that constantly.

#### The bug: 4-token pages mapped as if they were single cells

Ten of 44 real Pi requests died with `dflash2: window logits D2H: an illegal memory access was
encountered`. Not random ones — they landed on exact request sizes: **21,845**, **29,127**,
**43,690** and **123,789** prompt tokens. Those are the `--kv q4_0` VMM chunk boundaries to the
token, because the q4_0 KV pool maps in **2 MiB** granules and a cell is **288 B**
(`nkv 2 × 144 B` per head per cell): `2 MiB ÷ 288 B = 7,281.8` cells, so the boundary between chunk
`n` and `n+1` falls part-way through a 4-token QSA page, not between pages.

QSA addresses KV as `[page][head][4][dim]`, and `q4_kv_elastic.cu` mapped the pool as

```c
// before
const uint64_t b = static_cast<uint64_t>(std::max<int64_t>(cells, 0)) * per_cell + extra;
```

That covers `cells` cells. But endpoint `E` is not required to end on a page boundary: its **head 1**
sits in the last slot of page `ceil(E/4)`, i.e. at byte `ceil4(E) * 288`. For any `E` that is not a
multiple of 4 and lands near a chunk boundary, the pool mapped up to **336 B short** and the engine
touched mapped-by-length-but-not-actually-reserved VA. Hence `illegal memory access`, not corruption.

| | before | after |
|---|---:|---:|
| bytes mapped for endpoint `E` | `E × 288 + extra` | **`ceil4(E) × 288 + extra`** |
| 2 MiB pages under-mapped (of 36 at `--max-ctx 262144`) | **24** | **0** |
| endpoints unsafe (of 262,144) | **48** | **0** |

The fix is `((n + 3ull) & ~3ull) * per_cell + extra`, and `cells_mapped()` had the mirror-image bug:
it divided mapped bytes by `per_cell` and *claimed* the partial trailing page as usable cell space,
so the scheduler could be told it had 1–3 more cells than it could address. It now subtracts `extra`
first and rounds **down** to whole pages. Both hunks are in
[`patches/strata-wave81.patch`](../patches/strata-wave81.patch) (now 8 files, applies clean to
`7db50583`, `git apply --check` and 0 modified afterwards).

#### Verified three ways, not one

1. **Arithmetic invariant** — harness section 13 asserts `need_bytes(E) == ceil4(E) * per_cell` for
   **every one of the 262,144 endpoints** (0 mismatches), that the old formula under-maps exactly
   **24 boundary pages / 48 endpoints**, that **21,845 / 29,127 / 43,690 / 123,789** are all in that
   fatal set, that the new formula under-maps **0**, and that `cells_mapped()` goes from claiming
   unaddressable cells in **24 of 36** chunk counts to 0. The suite is now **113 checks, 0 failed**
   (was 105).
2. **The patch itself** — `git apply --check` on a clean `7db50583` tree, all 8 files.
3. **Live decode across the exact boundaries** — the failures only appeared when decode, not
   prefill, crossed the boundary, so the proof has to cross it during decode:

| boundary | prompt n | highest cell | window crossed **in decode** | decode tok/s | accept % | engine restarted |
|---|---:|---:|:---:|---:|---:|:---:|
| A | 21,825 | 21,872 | yes | 68.0 | 81.2 | **no** |
| B | 29,105 | 29,152 | yes | 77.9 | 83.3 | **no** |
| C | 43,669 | 43,716 | yes | 59.0 | 71.9 | **no** |

**3/3 crossed the window during decode, 0 crashes, 0 restarts, 0 `Xid`.** The same engine bay that
crashed 10 times in 44 requests ran the whole suite below — 8 harness turns plus a 12-turn
production session — with **0 crashes**, `engine_pid` unchanged across every one.

#### `reasoning_loop_recovery: "stop"` — tried, measured, reverted to `false`

The engine gained an option to stop a runaway reasoning loop by force. It does what it says on the
graded task and does real damage on real work:

| setting | effort | predicted tokens | finish | answer tokens | `REVIEW: DONE` | wall s |
|---|---|---:|---|---:|---:|---:|
| `stop` | low | 4,608 | `length` | 26 | **False** | 56.9 |
| `stop` | medium | 5,632 | `length` | 35 | **False** | 86.2 |
| `stop` | high | 2,560 | `length` | 35 | **False** | 38.5 |
| **`false` (shipped)** | medium | 24,701 | tool_calls → `stop` | 265 | **True** | 470.0 |

On `6_logic_deduction` it passes **2/2** (`'ACD'`, `finish: stop`, 2,642 reasoning tokens at
88.9 / 88.2 tok/s), so it is not a false-positive-firing heuristic. But on a real code-review prompt
it cuts the reply off mid-reasoning: `finish: length`, 26–35 answer tokens, no `REVIEW` marker. With
it `false` the same request burns the documented ~24.6k-token loop **and then completes the review.**
So it is reverted, and the live config carries `"reasoning_loop_recovery": false`.

#### Real Pi multi-turn agentic session (Suite B) — one continuous session, 0 crashes

Pi is a real terminal agent: it reads files, edits them, shells out, and keeps a conversation. This
is one session, three turns, `medium` effort, against the live gateway.

| turn | wall s | requests | prompt | reused | out | prefill s | **decode tok/s** | **output e2e tok/s** | accept % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 — read & propose | 77.5 | 2 | 16,379 | 3,513 | 4,413 | 13.6 | **69.3** | **57.0** | 69.0 |
| 2 — implement (`edit` + `py_compile` + `--help`) | 309.1 | 17 | 162,911 | **367,667** | 13,454 | 138.3 | **81.9** | **43.5** | 71.7 |
| 3 — write & run a unit test (`bash`) | 132.4 | 3 | **588** | **125,993** | 8,790 | **0.89** | **67.1** | **66.4** | 66.5 |

**Read the e2e column carefully — it is `out / wall_s`, not `(prompt + out) / wall_s`.** The
harness's own summary file prints an `e2e tok/s` of 269.2 / 583.0 / 71.1 for these turns, which
counted prompt tokens as though the model had generated them; a 162,911-token prompt cannot be
output. The true **output** end-to-end rate is `4,413 / 77.5 = 57.0`, `13,454 / 309.1 = 43.5` and
`8,790 / 132.4 = 66.4 tok/s`. Engine decode (69.3 / 81.9 / 67.1) is the faster, cleaner number; the
output-e2e figure is what a user waits for, tool latency included.

Turn 3 is the one to keep: **588 new prompt tokens against 125,993 reused, 0.89 s of prefill**, and
then 8,790 tokens at 67.1 tok/s. That is the resident-session win doing exactly what it is for — the
agent re-read its own file and the engine resumed from state.

Post-conditions were read off the filesystem, not from the model's words: `flag_in_source=True`,
`py_compile_ok=True`, `help_ok=True`, `help_has_flag=True`, `unit_test_file=True`,
`unit_test_exit=0`, `unit_test_ok=True`.

#### Real Pi refactor (Suite C) — `vision_gate.py`, 261 → 287 lines

One refactor turn on a real 261-line Python file, `medium`, 0 crashes:

| metric | value |
|---|---:|
| wall | **89.6 s** over 4 requests |
| **decode** | **82.6 tok/s** (`68.2 %` real accept, `1,558` PQ rounds + `366` suffix rounds) |
| lines | 261 → **287** |
| checks | `py_compile` ok, `--help` ok, **all 6 CLI flags kept** (`--base-url`, `--model`, `--api-key`, `--out`, `--png`, `--reply-out`), import has no side effects, **offline PNG build ok** (`PNG 979 True`) |

That is the workload people actually mean by "can I use this instead of a cloud model for coding":
read a file, restructure it into functions, keep the interface, prove it still compiles and still
runs.

#### Real 12-turn production session (Suite D) — 4.5K to 83K context, `medium`

This is not a benchmark script. It is one real user session through Pi, 12 requests, all `stop`, all
`reasoning_recoveries: 0`:

| # | prompt | reused | out | decode tok/s | output e2e tok/s | prefill s | accept % |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 33,448 | 13,558 | 2,618 | 69.1 | 47.8 | 16.9 | 62.9 |
| 2 | 36,081 | 0 | 997 | 60.7 | 21.6 | 29.8 | 64.8 |
| 3 | 4,560 | 0 | 531 | 68.2 | 46.2 | 3.7 | 67.9 |
| 4 | 15,643 | 5,090 | 323 | 67.0 | 22.6 | 9.5 | 66.8 |
| 5 | 37,107 | 0 | 248 | 70.5 | 7.2 | 30.8 | 63.1 |
| 6 | 23,141 | 0 | 3,053 | 64.9 | 46.1 | 19.1 | 64.7 |
| 7 | 52,927 | 0 | 2,560 | 66.5 | 30.7 | 44.7 | 63.3 |
| 8 | 26,205 | 0 | 842 | 67.0 | 24.5 | 21.7 | 63.4 |
| 9 | 55,500 | 0 | 223 | 78.8 | 4.5 | 46.5 | 66.8 |
| 10 | 67,298 | 55,722 | 3,233 | 76.3 | 61.1 | 10.6 | 70.1 |
| 11 | 70,553 | 0 | 205 | 78.7 | 3.3 | 60.1 | 67.9 |
| 12 | **82,878** | 70,757 | **8,225** | **85.7** | **76.7** | 11.3 | 72.0 |

**Decode across the session: `60.7–85.7 tok/s`, median `68.7`, mean `71.1`.** The peak is a real
`82,878`-token prompt at **85.7 tok/s decode / 76.7 tok/s output e2e** — 70,757 reused, 11.3 s of
prefill, 8,225 tokens out, 72.0 % accept. Decode does not decay with context here; if anything the
long turns are the fastest ones, because more context means more suffix candidates to hit.

**The honest cost, in the same table.** `reused = 0` on **8 of 12** turns. That is what
`--parallel 1` means: one resident session, and this session alternated with a second long Pi
conversation, so nearly every turn paid a full re-prefill of its own prompt — **30–60 s on the
36k–71k turns, 19–22 s at 23k–26k, 3.7 s at 4.6k**. Median **output e2e falls to `27.6 tok/s`** for
exactly that reason, and rows 5, 9 and 11 (7.2, 4.5, 3.3 tok/s) are short replies behind a 30–60 s
prefill. Decode stayed at 60–86 tok/s the whole time; the wall clock went into re-reading.

That is the trade this repo has been making since §9.12 and it is worth stating plainly: **one
session is fast, two long sessions interleaved are not.** If your workload is one agent, you get
68–86 tok/s. If it is two agents taking turns, you get 68–86 tok/s of decode buried behind a
re-prefill every time you switch, and a queue in front of the endpoint is the correct fix.

#### Suite A: the honest failure mode — open-ended prompts can still loop

The same endpoint, same engine, given a *single* open-ended "review this file" prompt with no
structure:

| effort | wall s | timed out | requests | reasoning tokens | answer tokens | `REVIEW: DONE` |
|---|---:|---:|---:|---:|---:|---:|
| `off` | 600.0 | **yes** | 33 | 0 | 38,218 | **False** |
| `low` | 600.0 | **yes** | 2 | 24,803 | 550 | **False** |
| `medium` | 226.8 | no | 2 | 24,681 | 265 | **True** |
| `high` | 305.7 | no | 2 | 24,594 | 406 | **True** |

`low`, `medium` and `high` all burn **~24.6–24.8k reasoning tokens** on this prompt; `medium` and
`high` get there and finish, `low` was killed at the cap. With thinking **off** the loop moves into
the tool channel instead: 33 requests, 38,218 answer tokens, and 33 tool calls — one `read` and then
32 `bash` calls that kept re-paging the same file five slices at a time (`grep -n … | sed -n
'60,200p'`, then `'200,360p'`, and so on) before drifting into exploratory `python3 -c` snippets.
`REVIEW: DONE` never appears.

So the loop is real, effort-dependent in shape (a reasoning loop at `low/high`, a tool loop at
`off`), and **not fixed by the `stop` option**, which just truncates the answer. Structured prompts —
"add flag X to this file, run `--help`, keep the flags" — do not trigger it at all, which is
precisely why Suites B, C and D are clean and Suite A is not. This is a 35B model on a 12 GB card,
not a frontier model, and an adversarial or open-ended prompt is where you feel it.

#### Reproducing this section

Raw artifacts: `/tmp/pi-real-bench-v2/{pi_real_v2_results.json,pi_real_v2_summary.md,raw/*.jsonl}`
(Suites A/B/C, the `stop` A/B, the boundary proof) and the live engine's own request log for Suite D
(`/tmp/skynet_metrics.json`, 12 requests, ids above). The two artifacts in this repo are unchanged:
the patch ([`patches/strata-wave81.patch`](../patches/strata-wave81.patch), 8 files, applies to
`7db50583`) and the harness ([`tests/test_sampled_spec_pq.cpp`](../tests/test_sampled_spec_pq.cpp),
`g++ -O2 -std=c++20`, **113 checks, 0 failed**, no GPU).

<a id="917"></a>

### 9.17 Head-to-head against L0xRE-Runtime v0.1.8.1 (`qwen4-1m`) & architecture audit (2026-12-14)

Everything above measures this project against itself. This section measures it against somebody
else's engine on the same card, and then audits what that engine's memory design costs. **L0xRE-Runtime
v0.1.8.1** (`l0xre-v0.1.8.1 linux-sm86`) is an independent serving stack: an Escha/BeeLLaMA-derived
`llama-server` with host-resident KV (`L0XRE_QWEN4_KV_HOST=1`), a tiled/pooled `q4_0` QSA attention
cache (`L0XRE_QWEN4_QSA_TILED=1`, `STAGE_CELLS=32768`), DFlash2 speculation at `n_max=3` and
on-demand vision (`L0XRE_VISION_ONDEMAND=1`), serving **`Qwen4-35B-A3B-Low-v2.1`** — the same model
family Strata serves — with a **1,048,576-token** window from profile `qwen4-1m` and `--low-vram off`.

The test conditions are the ones this repo has used all along, so the numbers are comparable: the same
Skynet box (**RTX 3060 12 GB**, **15.25 GiB RAM, 0 swap**), `open-webui` and `whisper-asr` retired,
`llama-swap` paused so nothing else competes for a byte, `temperature 0.0`, seed 1234,
[`wave7_shootout.py`](wave7_shootout.py) for the ladder and [`quality_battery.py`](quality_battery.py)
/ [`vision_gate.py`](vision_gate.py) for the gates. Engine-reported timings, streamed, no proxy.

#### Quality: exact parity, `16/18` vs `16/18`

| suite | L0xRE `qwen4-1m` | Strata A3 (§9.15) | failing case |
|---|---|---|---|
| hard battery (Q1) | **7/8** | **7/8** | `1_combinatorics`, both wrong: `6524` / `6396` against `6252` |
| coding `pass@1` (Q2) | **5/6** | **5/6** | `glob_matcher`, both on `'*.py' vs 'main.py'` |
| tools (Q3 contract) | **4/4** | **4/4** | — |
| **total** | **16/18** | **16/18** | identical cells |

L0xRE passes `nonstream_tool_call`, `stream_tool_call` (reassembled from deltas),
`tool_role_roundtrip` (`"The temperature in Paris is 17°C."` from a `tool` message) and
`structured_json` (`status=degraded, services=3, incident_count=2`) on `json_schema` without falling
back to `json_object`. Its one coding failure is the same one Strata has had since Wave 7 —
`glob_matcher`, on the `'*.py' vs 'main.py'` case — with L0xRE's run failing **9 of 13** checks and the
model's own `got False want True`: two unrelated engines, one shared weakness in the model, which is
the correct reading of a parity result.

| long-context and vision | L0xRE `qwen4-1m` | note |
|---|---|---|
| needle 100k | **PASS**, `98,152` tok, `112.19 s` | `YUR6QEDKXM` in the reply |
| needle 200k | **PASS**, `197,022` tok, `257.93 s` | `FYU4YRNDZF` in the reply |
| vision 400×200 PNG | **PASS**, `3.998 s` | `(1) Red (2) Blue (3) 3060`, digits asserted |
| vision reclaim | **669,435,136 B** (638 MiB) released | `vision_ondemand: workspace_released=1 weights_released=1` |

Both needle prompts are the *same token counts* §9.15 used on Strata, so the pass/fail column is a
direct comparison even though only L0xRE published wall times here.

#### Speed at `temp 0.0`: close at 128k, behind everywhere else

Same harness, same rungs, same prompt sizes. The Strata column is the **Wave 7 FAST live** ladder from
§9.12 — the last full 2k–256k ladder this repo has on this card. Wave 8.1's `A3` improves
*sampled* decode (§9.15) and prefill by `+14–21 %` via `--chunk 512`, but no 2k–256k greedy ladder was
re-run after it, so read the Strata column as a floor, not as A3's best.

| Rung | Prompt | L0xRE decode | Strata decode | Δ | L0xRE prefill | Strata prefill | Δ | L0xRE TTFT | Strata TTFT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2k | 1,928 tok | 77.80 | **104.63** | −25.6 % | 538.4 | **1,061.3** | −49.3 % | 3.58 s | **1.82 s** |
| 4k code | 3,668 tok | 69.56 | **72.69** | −4.3 % | 385.3 | **1,034.7** | −62.8 % | 9.52 s | **3.54 s** |
| 16k | 15,398 tok | 73.77 | **94.68** | −22.1 % | **1,068.3** | 1,060.8 | +0.7 % | **14.41 s** | 14.51 s |
| 64k | 62,089 tok | 70.69 | **87.57** | −19.3 % | **1,372.7** | 1,036.1 | **+32.5 %** | **45.23 s** | 59.93 s |
| 128k | 117,039 tok | 76.00 | 76.31 | −0.4 % | **1,033.1** | 1,003.5 | +3.0 % | **113.28 s** | 116.63 s |
| 256k | 234,844 tok | 49.91 | **57.41** | −13.1 % | **1,431.7** | 938.9 | **+52.5 %** | **164.04 s** | 250.14 s |

Two real wins for L0xRE, and both are prefill, not decode: **1,372.7 tok/s at 64k** and **1,431.7 tok/s
at 256k** against Strata's `1,036–939`, i.e. `+32 %` and `+52 %`, worth **`−14.7 s`** of TTFT at 64k and
**`−86 s`** at 256k. That is the Host-KV/tiled-QSA design doing what it is for: a long prompt streams
through a paged host cache instead of a card-resident `q4_0` window. Decode is the mirror image — it
loses `4–26 %` at every rung except 128k, where the two are inside noise (`76.00` vs `76.31`, `−0.4 %`),
and it is `−25.6 %` at 2k. Its short-prompt prefill (`538` / `385 tok/s`) is the worst number in the
table and the reason its TTFT at 2k is `3.58 s` where Strata needs `1.82 s`.

The `c2` rung is **not** a like-for-like cell and the table deliberately does not pretend it is: the
harness reports an **aggregate** for L0xRE (`26.61 tok/s` = 320 completion tokens over `12.03 s`) with
per-stream prefill `760.4 tok/s` and `10.11 s` TTFT, while §9.12 publishes **per-stream decode**
(`85.72 + 89.41 tok/s`) over different per-stream walls (`7.31 / 17.34 s`). Two streams on one slot
mostly measure the queue, and L0xRE's `10.11 s` TTFT is where its second stream spent the wait.

#### Speed at `temp 1.0` with thinking on: the `2.5×` that decides this

Greedy parity at 128k is not what a gateway serves. The probe both engines were built for is a ~4k code
refactor at production sampling with thinking enabled (`s3` in §9.15), and there the gap is not a
percentage:

| `s3` 4k rewrite, `temp 1.0`, thinking on | decode tok/s | draft acceptance |
|---|---:|---:|
| **Strata A3** (exact `min(1, p/q)`, suffix + top-16 PQ) | **144.6 ±8.9** (n4) | **90.3–94.1 %** |
| L0xRE `qwen4-1m` (DFlash2, `n_max=3`) | 57.17 | **54.82 %** (1,865 / 3,402) |

**`2.5×` for Strata, and the mechanism is the acceptance rate, not the decode kernel.** DFlash2 offers
a 3-token tree to a *sampled* target; at `p_min 0.0` it accepts `54.82 %` of its drafts, so
`mean len = 2.64` tokens per round. Strata's suffix index proposes one-token continuations that the
exact `min(1, p/q)` rule accepts at `90.3–94.1 %`. Same card, same model, same output distribution by
construction — the difference is that one of them is lossless at temperature.

#### The dominant finding is memory, and it is not close

A 0.5 s sampler (`/proc/meminfo` + the engine's `VmRSS`) around both runs:

| metric | run 1 (18:15–18:50) | run 2 (18:53–19:03) |
|---|---:|---:|
| `VmRSS` peak | **19,150,148 kB = 18.3 GiB** @18:50:00 | 18,943,600 kB = 18.1 GiB @19:01:15 |
| `AnonPages` peak | **14,148,288 kB = 13.5 GiB** @18:20:23 | 13,583,788 kB = 13.0 GiB |
| `MemAvailable` **minimum** | **1,880 kB = 2 MiB** @18:40:05 | 177,672 kB = 174 MiB |
| `Cached` peak | 2.0 GiB | 1.7 GiB |

An 18+ GiB resident process on a **15.25 GiB** box with **no swap** is not a tuning problem; it is a
kernel-visible one. `MemAvailable` reaching **2 MiB** means every page fault has to evict something,
and what it evicts is the model's own mmap'd GGUF pages, which the next token re-reads from the SSD.
That is the thrash, measured in the engine's own log, on the same task before and after the pressure:

| task | clean | under pressure | cost |
|---|---:|---:|---:|
| 3,000-token generation | **57.17 tok/s** | 20.62 tok/s | **2.8×** |
| 174-token generation | 77.80 tok/s | **19.53 tok/s** | **4.0×** |

A `350k` probe never finished: it was abandoned with **83–85 MiB** free. And the run ended the way the
arithmetic says it must:

```
[Mon Dec 14 18:50:26 2026] Out of memory: Killed process 931391 (llama-server)
  total-vm:151673692kB, anon-rss:1752256kB, file-rss:8586520kB, shmem-rss:8832028kB,
  UID:1001 pgtables:52896kB oom_score_adj:1000
```

`oom_score_adj=1000` is the operator's own kill-me-first marker, and the kernel took it. `0 Xid`:
every `Xid 31` in this box's log is from **Sat Dec 12** and `strata-q4-lite`; the L0xRE run produced
none, so this is host exhaustion, not a GPU fault.

Two profiles ship as the answer to small cards and both are unusable here: `presets/low-8gb-hybrid.json`
(`profiles/qwen4-8gb.json`) and `presets/mid-12gb-hybrid.json` (`profiles/qwen4-mid-12gb.json`) **both
carry `--load-mode none`**, which reads the weights into anonymous memory instead of mapping them —
the audit measured **24.3–29.1 GiB** of `AnonPages` for them. On 15.25 GiB with 0 swap that is an OOM
before the first token. The preset that ran (`qwen4-1m`) keeps `mmap` and survives by thrashing;
neither shape fits this box.

#### Where the 4.46 GiB of `Shmem` actually comes from

The audit saw **4.46 GiB** of `Shmem` on this box and asked the obvious question. It is real, it is
recoverable, and none of it is the GPU driver:

| bucket | size | what it is |
|---|---:|---|
| `/tmp/t.part` | **3.68 GiB** | stale partial copy of `Qwen4-35B-A3B-Compact.strata` (mtime Dec 9 18:05, **no open fd**, header byte-identical, truncated at 3.95 GB of an 11.49 GB model) |
| other `/tmp` artifacts | ~0.46 GiB | `eng.str` 241 MiB, `strata-q4-lite.w81-stageC` 125 MiB, two `llama-swap` binaries 88 MiB, `pfx` 14 MiB |
| `/dev/shm`, `ipcs -m`, deleted fds | **0** | every container's `/dev/shm` is the default 64 MiB and empty; no SysV segments; nothing deleted-but-open |
| `/run` | 1.1 MiB | — |

`/tmp` is **tmpfs** on this box (`size=7995756k`), which is the whole answer: file bytes in `/tmp` *are*
`Shmem`, and with **0 swap** they cannot be reclaimed at all — a tmpfs page has no backing store to
write back to, so `MemAvailable` cannot take it and the allocator can only evict other people's pages.
`4.1–4.5 GiB` of `/tmp` is therefore `4.1–4.5 GiB` permanently subtracted from a 15.25 GiB box, and
**3.68 GiB of that is one abandoned file**. Deleting `/tmp/t.part` is free: the complete model lives at
`/models-cache/qwen4-strata/Qwen4-35B-A3B-Compact.strata` (11,489,329,152 B, the served file), and
nothing has it open.

The other `Shmem` in this box is live engine memory, not garbage, and it is worth knowing which is
which. While `strata-q4-lite` runs, it holds **3.25 GiB** of anonymous *shared* memory
(`MAP_SHARED|MAP_ANONYMOUS`, visible as `/dev/zero` mappings in `smaps`, `RssShmem 3,407,340 kB`) for
its Host-KV pool; during the L0xRE runs the OOM'd `llama-server` was holding **8.42 GiB** the same way
(`shmem-rss:8832028` above) for CUDA-pinned host buffers. That memory *is* the technique — KV and
weights staged on the host — so it comes back only by stopping the engine, and it is exactly why the
technique needs RAM headroom rather than a 12 GB card and a 15 GiB host.

#### Re-test on a clean `/tmp`: the `4.13 GiB` was the whole story

The audit above ended with a cheap recommendation — delete `/tmp/t.part` — so it was done, and then the
entire campaign was re-run on the same box, same driver, same engine (`l0xre-v0.1.8.1 linux-sm86`,
profile `qwen4-1m`, `--low-vram off`, `oom_score_adj=1000`). Every candidate was verified unused before
deletion: `lsof` is not installed on Skynet, so each path was checked by scanning `/proc/*/fd`,
`/proc/*/maps`, `cwd`, `root` and `exe` — no FD, no mapping, no unit, no config referenced any of them.

| path | size | open FD | deleted |
|---|---:|---|---|
| `/tmp/t.part` | 3,949,516,528 B | none | yes |
| `/tmp/eng.str` | 251,791,385 B | none | yes |
| `/tmp/strata-q4-lite.w81-stageC` | 130,467,952 B | none | yes |
| `/tmp/llama-swap.bin` | 45,928,331 B | none | yes |
| `/tmp/llama-swap-bin` (identical `sha256`) | 45,928,331 B | none | yes |
| `/tmp/pfx` (python venv) | 14.7 MB | none | yes |

Measured with `llama-swap` still running, same session, `sync` + 3 s settle — this is the number that
decides the section:

| metric | before | after | delta |
|---|---:|---:|---:|
| `Shmem` | 7,668,384 kB (7.31 GiB) | 3,335,088 kB (3.18 GiB) | **−4,333,296 kB = −4.13 GiB** |
| `MemAvailable` | 5,233,284 kB (4.99 GiB) | 9,560,564 kB (9.12 GiB) | **+4,327,280 kB = +4.13 GiB** |
| `df -h /tmp` | 4.2 G used (55 %) | 9.5 M (1 %) | −4.19 G |
| `AnonPages` | 2,184,364 kB | 2,184,680 kB | unchanged |

`/health` 200 after **150 s**; GPU **11,316 MiB** after load, `MemAvailable` 5.03 GiB. Nothing else
changed. Then the same three checks, in the same order:

| check 1 — before any long request | prompt tok | prefill tok/s | decode tok/s | draft acc. | TTFT |
|---|---:|---:|---:|---:|---:|
| 2k greedy (cold, task 0) | 1,868 | 394.0 | 60.63 | 67.9 % | 6.61 s |
| 2k greedy (task 57) | 1,868 | 110.3 (cached) | **107.32** | 67.9 % | 1.06 s |
| 4k rewrite, `t 1.0`, thinking on (task 111) | 3,476 | 828.5 | 56.82 | 59.6 % | 21.0 s |

| check 2 — beyond 256K | prompt tok | prefill tok/s | TTFT | decode tok/s | draft acc. | needle | min `MemAvailable` |
|---|---:|---:|---:|---:|---:|---|---:|
| **needle 350K** | 345,346 | 862.6 | 401.2 s | 61.33 | 64.6 % | **PASS** `M78FBB26TV` | **4.20 GiB** (4,402,364 kB) |
| **needle 500K** | 495,281 | 794.0 | 624.7 s | 54.32 | 52.6 % | **PASS** `S665ZMKK8D` | **4.13 GiB** (4,331,044 kB) |

Neither probe was aborted, and the abort line is 512 MiB — the floor sits **8×** above it. The 350K cell
had never finished before: it was abandoned with 83–85 MiB free.

| check 3 — after both long probes | decode tok/s | vs check 1 | draft acc. | answer |
|---|---:|---:|---:|---|
| 2k greedy | 105.94 | **0.99×** | 67.9 % | byte-identical |
| 2k greedy (repeat) | **106.83** | **1.00×** | 67.9 % | byte-identical |
| 4k rewrite, `t 1.0` | 88.57 | 1.56× (cold-inflated baseline) | 59.6 % | byte-identical |

And the cell that used to collapse, in the exact shape this section measured it — a 3,000-token
generation at `temp 1.0` with thinking on:

| run | prefill tok/s | decode tok/s | draft acc. |
|---|---:|---:|---:|
| clean, after load | 438.9 (cold) | **81.49** | 80.8 % |
| after a 350K needle, same session | 1,199.4 | **106.97** | 80.8 % |

The 350K needle was repeated inside that session and passed again (`M78FBB26TV`, prefill 864.4, min
`MemAvailable` 4.26 GiB), so the pressure was real: the engine's host pool stays resident after the
request (`RssShmem` 8,832,028 kB, unchanged from the 18:50 OOM).

| memory envelope over the whole retest | value |
|---|---|
| `VmRSS` peak | 19,265,400 kB (18.37 GiB) @19:41 — the same shape as the 18:50 OOM (19.1 GiB) |
| engine `RssShmem` | 8,832,028 kB (fixed host-KV pre-allocation) |
| `AnonPages` peak | 1,987,280 kB (1.90 GiB) |
| `MemAvailable` minimum | **4,331,044 kB (4.13 GiB)** @19:40, during needle 500K |
| OOM kills / `Xid` / `NVRM` | **0 / 0 / 0** (every `Xid 31` in `dmesg` is Dec 12, `strata-q4-lite`) |

**So the diagnosis in this section was right and the verdict written from it was wrong by one
subtraction.** The old failures — the `2.8–4×` thrash, the `2 MiB` floor, the OOM kill, the `350k`
probe that never finished, `57.2 → 20.6 tok/s` after pressure — were all one abandonware file in
tmpfs that had no backing store and therefore could not be evicted. With it gone the same engine on the
same card passes needle at **350K and 500K**, holds `1.00×` of its 2k rate across both, and *gains*
decode after pressure (`81.5 → 107.0`) instead of losing `2.8×` of it. Two caveats stay: the 4.13 GiB
is **tmpfs hygiene, not capacity** (a fresh multi-GiB staging file in `/tmp` re-creates the old
margin), and the box now sits at ~4.1 GiB free with the engine up, so nothing else resident is
affordable beside it.

#### Gate 2 in `llama-swap`: it starts, it passes vision, and it still cannot stay

With the standalone engine green, the open question became deployment — can `qwen4-1m` serve behind
the gateway, in the container, under repeated traffic? The container is not the obstacle: glibc
**2.39** (`2.39-0ubuntu8.9`, comfortably above the `>= 2.39` the binary needs, and its real symbol
floor is only `GLIBC_2.34` / `GLIBCXX_3.4.21` / `CXXABI_1.3.9`), `CAP_IPC_LOCK` present for the pinned
host KV, `libcuda.so.620.70.10` injected and seeing the card, and the bundled `vendor/` libs resolving
through `RUNPATH=$ORIGIN/../vendor`. Two mechanics had to be worked around, neither of them glibc:
`python3` is **absent** in the image, so `launch.py` cannot run and the profile's 20 `L0XRE_*` variables
plus its server argv were transcribed into the YAML; and the model path had to move from the broken
`/models-cache/l0xre/...` symlink (it points at `/mnt/models`, which is mounted as `/models` there) to
**`/models/l0xre/qwen4-low-v2.1`**, where all four shards are real files with verified GGUF magic.

It came up, and the gates passed:

| gate 2 step | result |
|---|---|
| cold swap from `qwen4-gsq-256k` | state `ready` at **178.1 s**, first answer at **188.1 s**, `MemAvailable` min **4.58 GiB** |
| warm `/health` / warm status | **200** |
| vision, warm | **PASS `2.735 s`**, `(1) Red (2) Blue (3) 3060`, NVML min **541 MiB** (the `55.817 s` one is the cold call made *during* the swap) |
| 2k greedy rung, inside the container | TTFT **166.767 s**, total `266.425 s`, 354 tokens, decode **3.5 tok/s** |

Then repeated requests inside the container, and the design shows its cost: shard 1 arrives over **NFS**
and the working set is **25.9 GB** against **15.6 GiB** of RAM, so decode fell
**`68.86 → 27.46 → 4.37 → 1.31 tok/s`** as requests accumulated — `llama-server` at ~19 GB RSS, 8.8 GB
of it the mmap. Same non-executable arithmetic as before: the box is short ~10 GB of RAM, not of
tuning.

**Rolled back.** `qwen4-gsq-1m` is back on the Wave 7 `llama.cpp` profile
(`/opt/llama/llama-cpp-wave7-sm86-znver4/llama-server`, `-c 1048576 -ub 16 --no-op-offload
-n-cpu-moe 40 --moe-cache-mib 448`, `LLAMA_QWEN4_PLE_CACHE=1`) at **`39.9 tok/s`** and **`52 s`** to
load, which is a working 1M endpoint rather than a fast failing one. The L0xRE tree stays installed on
the host as an option, and the config records exactly what would bring it back: **32 GB of RAM**, or
shard 1 moved from NFS to the local SSD.

#### Verdict

**The engine is sound; this host is too small for it, by one `Shmem` subtraction and one NFS shard.**
Nothing in the L0xRE run is a wrong answer: `16/18` against `16/18` is a genuine quality tie, it wins
long prefill by `+32 %` / `+52 %`, and on a clean `/tmp` it passes needle at 350K *and* 500K with a
4.13 GiB floor, `0 OOM` and `0 Xid`. What fails is the deployment arithmetic: inside the gateway under
repeated traffic its 25.9 GB working set (NFS shard 1 + mmap) collapses decode to `1.31 tok/s` on
15.6 GiB, so it is **not deployed** and `qwen4-gsq-1m` stays `llama.cpp` at `39.9 tok/s`.

**It becomes the better 1M profile at 32 GB RAM** — that is now the only blocker left, since the
`4.13 GiB` of tmpfs garbage is gone and the small-card presets were never going to run here
(`--load-mode none` measured `24.3–29.1 GiB` of `AnonPages`). With shard 1 on local SSD instead of NFS
the same box may already be enough.

**The one technique worth porting to Strata, and it is cheap — and it is now ported.**
`L0XRE_VISION_ONDEMAND=1` releases the vision workspace and weights when a request carries no image —
measured **669,435,136 B (638 MiB)** reclaimed per call (`workspace_released=1 weights_released=1`).
Strata instead paid a fixed `--vision-reserve-mib 768` floor for a capability that is idle on almost
every request; §9.15 already records the cost of these reserves (`217 MiB` free at a 4k context after
`--chunk 512` took its share). §9.18 is that idea implemented on the Strata side as
`--vision-ondemand`, and it buys more than the 638 MiB did: with the floor gone, the expert pool goes
from **`85.7 %` to `96.0 %`** of the bytes in VRAM. The Host-KV prefill win is the interesting one, but
carrying it means a host-resident KV design and its memory footprint with it, which is the trade this
box just lost.

#### Reproducing this section

The three harnesses are in this repo and unchanged by this section:
[`wave7_shootout.py`](wave7_shootout.py) (`--groups speed,quality,tools --max-ctx 262144
--temperature 0.0 --seed 1234`), [`quality_battery.py`](quality_battery.py),
[`vision_gate.py`](vision_gate.py). Engine-side evidence is the L0xRE server's own log
(`/tmp/l0xre-shootout/l0xre_server.log`, `/tmp/l0xre-shootout/l0xre_server_run2.log`: the
`draft acceptance = 0.54821 (1865 accepted / 3402 generated)` line, the `57.17 tok/s` and
`20.62 tok/s` `eval time` lines, and `vision_ondemand: ... target_reclaimed=669435136`), the 0.5 s
memory sampler over both runs, and `journalctl -k` for the OOM record. The JSON reports the first two
runs wrote lived under `/tmp` — tmpfs, and not archived; the numbers above are theirs, read at run
time. The re-test is archived with its probes (`l0xre_retest_probe.py`, `l0xre_long3k.py`), per-phase
JSON, 0.5 s telemetry CSVs, both server logs, `dmesg.txt` and `docker-compat-probe.txt` under
`scratch/l0xre-retest/`.

One harness change came out of this and applies to the tables above: `wave7_shootout.py`'s gate used to
treat an **empty** group as a pass (`all([]) == True`), so a run that measured nothing printed
`GATE: PASS`. It now reports `pass` / `fail` / **`skip`** per group, and the overall verdict is `PASS`
only when all three groups ran and passed, `FAIL` if any failed, `SKIP` when nothing failed but a group
had no cases — the audit's own artifact was a live example, with `"cases": []` beside
`"gate": {"pass": true}`. `--strict` exits non-zero on `SKIP`, because an incomplete gate is not a
green one.

<a id="918"></a>

### 9.18 Wave 8.3 — VMM on-demand vision (`96.0 %` experts in VRAM, zero post-`RESUME` CPU fallback)

§9.17 closed with the one technique worth taking from L0xRE: `L0XRE_VISION_ONDEMAND=1`, which releases
the picture weights and workspace when a request carries no image. Strata paid for that capability
whether or not it was used, in the most expensive currency on this card — a fixed
`--vision-reserve-mib 768` of expert bytes. Wave 8.3 implements the same idea inside the engine, as
`--vision-ondemand` / `STRATA_VISION_ONDEMAND=1`, and it buys more than the 638 MiB the audit measured:
with the floor gone, the elastic expert tier takes **`96.0 %`** of the bytes onto the card.

#### The patch, and the build

| | value |
|---|---|
| patch | [`patches/strata-wave83.patch`](../patches/strata-wave83.patch) — **14 files, +1773/−152**, `sha256 542af4ac…` |
| base | `Niko1221/Strata` **`7db50583`** (`git apply --check` clean; `0` modified afterwards) |
| binary | `strata-wave83/strata-q4-lite`, `sha256 58bc8088…`, built **on Skynet** with `nvcc 12.4.131`, `102/102` steps, **0 errors** (`-DQ4LITE_CUDA_ARCH=86 -DQ4LITE_BW_Q4=ON`) |
| new in the engine | `engine/include/strata/core/vmm_lease.hpp` (+182, the lease itself), `ling32_vision_gpu.{cu,hpp}` (+215), `q4_vision.hpp` (+108), `q4_serve.hpp` (+195/−65), plus `terminal/serve/server.py` (+44/−3) and `server_parts/core.py` (+54) to expose the flag |
| new harness | `engine/tests/q4lite/test_vision_ondemand.cpp` (+479), mirrored here as [`tests/test_vision_ondemand.cpp`](../tests/test_vision_ondemand.cpp) |

The mechanism is a **lease, not a reserve**. `VmmLease` takes one address range from the elastic
tier's `ChunkPool` at start-up — `1,082 MiB` of *addresses*, `0 MiB` of card — and a request that
carries a picture borrows chunks from the same pool the experts live in, then gives them back:

```
[vision] ondemand: 1082 MiB of addresses reserved, 0 MiB on the card until a picture arrives
        (852 MiB of weights, 225 MiB of activations for 1024 tokens)
[vision] ondemand=1, reserve=0 MiB (VMM lease from ChunkPool)
[vision] ondemand: borrowed=436 chunks (872 MiB), released=436 chunks, gpu_encode=0.09 s
```

#### Placement: `85.7 %` → `96.0 %`, floor `1,561` → `793 MiB`

Same profile otherwise: `--max-ctx 262144 --kv q4_0 --chunk 512 --ram-reserve-mib 8192`, DFlash2
`q4_0-selq4`, one slot.

| | Wave 8.2 (deployed) | **Wave 8.3 (deployed)** |
|---|---|---|
| expert bytes on the card | `7,134 MiB` (**`85.7 %`**) | **`7,902 MiB` of `8,189` (`96.0 %`)** |
| expert bytes left in pinned host RAM | not itemised in §9.15 | **`287 MiB`** — `411` of `9,240` experts |
| floor kept free | `1,561 MiB` (vision `768` + drafter `793`) | **`793 MiB`** (drafter only) |
| vision cost when idle | `768 MiB` of experts, always | **`0 MiB` physical**, `1,082 MiB` of VA |
| tier chunks | — | `3,951 of 4,095` on the card, `0` given to the KV, `0` taken back |

From the engine's own start log (`--vision-reserve-mib 0` replaces `768`):

```
strata-q4-lite: note: VRAM reserve 640 -> 793 MiB for the DFlash2 drafter (prefill chunk 512, pack 213 MiB)
q4lite tier: 7902 of 8189 MiB of experts on the card (96.0 % of the experts), the rest in pinned RAM; floor 793 MiB, 10.5 s
tier: 3951 of 4095 chunks of experts on the card (96.0 % of the experts), 0 chunks given to the KV, 0 taken back
usage tracking: 674 rounds, 6648 swaps, 99.9 % of the routed experts were on the card (first round 95.0 %, now 100.0 %)
drive reads of experts: 0 (every expert was in VRAM or pinned RAM)
```

`99.9 %` of routed experts on the card with **`0` drive reads** is the placement number that actually
matters in decode; the `85.7 → 96.0` is the pool it had to work with.

#### The vision gate: the CPU fallback is gone

The §9.15 failure this section exists for was specific — after a 17.5k `RESUME` the grown KV ate the
reserve and the picture forward died with `cudaMalloc … out of memory`, falling back to the CPU encoder
and answering in `5.3 s`. Both sides of that are now measured on the GPU path:

| gate (`vision_gate.py`, 400×200 PNG, `3060` asserted) | result |
|---|---|
| **fresh engine**, cold card | **PASS `4.837 s`** — `gpu_encode=0.09 s`, encode **`2.43 s (gpu)`**, `borrowed=436 chunks / 872 MiB`, `released=436`, NVML min **`309 MiB`** |
| **after `17,707` prompt tok + `1,600` out** (`df2=3 pq_active=2`) | **PASS `3.165 s`** — encode `1.11 s (gpu)`, `borrowed=436 / released=436`, NVML min **`171 MiB`**, **`0 cudaMalloc OOM`, `0 CPU fallback`** |

Both replies are `(1) Red. (2) Blue. (3) 3060.` The lease is exactly symmetric — `436` chunks borrowed,
`436` released on both runs, and the second run releases them from a card that is `138 MiB` tighter than
the first. The post-`RESUME` cell is the same shape that used to fall back, and it is now **`1.7×`
faster than the cold one** because nothing is being encoded on the CPU.

#### Speed: one cell better, one cell worse, honestly

Engine-timed, same harness, same prompts as §9.15's `s1`/`s2`/`s3`/`s6`; `s3` and `s6` are `n4`/`n3`
after one discarded warm-up. Min free VRAM across every probe: `171 MiB`.

| probe | Wave 8.2 | **Wave 8.3** | Δ |
|---|---:|---:|---:|
| `s1` 2k prose, greedy | 80.2 | **80.3** | +0.1 % |
| `s2` 4k code edit, greedy | 134.3 | **137.6** | **+2.5 %** |
| `s3` 4k whole-file rewrite, `t 1.0` | 144.6 ±8.9 | **145.4** (peak **158.5**) | +0.6 % |
| `s6` 16k agent, `t 1.0` | 66.4 | **63.0** | **−5.1 %** |
| `s6g` 16k agent, greedy (new cell) | — | **69.5** mean / `70.5` median | — |

Prefill is unchanged and still `--chunk 512`'s: `1,154–1,351 tok/s` across the probes. Acceptance rose
with the placement: `s3` **`94.0 %`** mean over `n4` (`92.3–95.6 %`, against `90.3–94.1 %` in §9.15),
`s2` `89.6 %`, `s6` `66.0 %`, `s6g` `35.3 %`.

**The `s6` regression is real and worth stating plainly.** `63.0` against `66.4` is `−5.1 %`, and it is
outside the `n3` spread for the cell (`62.4–64.6`), so it is not noise. The likely mechanism — a
hypothesis, not a measurement — is that a 16k prompt still grows the KV out of the same elastic pool
(`q4lite elastic: KV grows to … (0 chunks from free card memory, 10 taken from the experts)`), and the
pool now holds ~`768 MiB` more expert bytes chosen for `s1`-shaped traffic. The trade is worth taking:
`+2.5 %` on the greedy code edit, `+0.6 %` on the sampled rewrite that is this profile's headline, and
a vision capability that costs nothing when unused, against `−5.1 %` on one 16k sampled cell.

#### Real Pi production session on Wave 8.3 (19 turns, 25.4K → 140.9K context)

The probe ladder above is fixed-prompt traffic, and it cannot answer the question this section
exists for: does the extra `768 MiB` of resident experts change anything for an agent working through
a *growing* conversation? So the §9.16 Suite D setup was pointed at the live `qwen4-gsq-256k` profile
with one structured task on `benchmarks/vision_gate.py` — add `--json-out PATH` and `--self-check`,
keep every existing CLI flag and default, touch one file. One user prompt became **19 model
round-trips** (2026-12-14 `21:10:46` → `21:43:11` UTC), read out of `llama-swap-metrics.sqlite`
(`activity` **plus its `-wal`**, where the session rows live; the main file was checkpointed at
`20:36`) and cross-checked line by line against Pi's own transcript.

| | value |
|---|---|
| engine | `strata-wave83/strata-q4-lite`, pid `1043421`, started `20:36:19Z`, `--max-ctx 262144 --kv q4_0 --spec 6 --draft dflash2 --parallel 1 --vision-reserve-mib 0` |
| effort / cwd | `medium`; `.t3/worktrees/skynet-inference/t3-081155bd-ca48eaf674981222` |
| context | `25,378` → **`140,869`** tokens |
| generated | **`76,516`** tokens out, **`65,527`** of them reasoning; `1,271,117` new prompt tokens on `263,249` reused |
| wall | **`1,944.1 s`** of request time inside a `1,944.6 s` span |
| finish | `18` × `toolUse`, `1` × `stop` (turn 19, the final answer), `19/19` HTTP `200`, `error_msg` empty |
| the work | `benchmarks/vision_gate.py` **`+124/−7`**, one file (`131` changed lines); `--self-check` **`3/3` PASS**, exit `0`; `--help` still lists all twelve original flags plus the two new ones |

| # | prompt | reused | out | reason | decode tok/s | output e2e | prefill s | accept % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 25,378 | 0 | 113 | 9 | 76.4 | 4.8 | 22.10 | 61.3 |
| 2 | 28,250 | 25,490 | 149 | 46 | 81.0 | 31.5 | 2.87 | 69.2 |
| 3 | 36,883 | 28,398 | 123 | 53 | 88.6 | 13.5 | 7.68 | 77.5 |
| 4 | 51,327 | 37,005 | 220 | 121 | 64.3 | 13.5 | 12.81 | 61.2 |
| 5 | 54,072 | 0 | 272 | 173 | 78.3 | 5.5 | 45.62 | 66.4 |
| 6 | 58,358 | 0 | 132 | 33 | 97.1 | 2.6 | 49.58 | 73.0 |
| 7 | 62,948 | 0 | **19,417** | 16,552 | **91.6** | 73.0 | 53.69 | 72.9 |
| 8 | 82,443 | 0 | 1,304 | 1,195 | 63.8 | 14.2 | 71.23 | 64.6 |
| 9 | 83,766 | **83,747** | 3,513 | 857 | **125.2** | **124.1** | **0.19** | **86.3** |
| 10 | 87,357 | 0 | 853 | 760 | 73.8 | 9.8 | 75.66 | 65.3 |
| 11 | 88,501 | 0 | 108 | 14 | 111.5 | 1.4 | 76.65 | 74.1 |
| 12 | 88,932 | 88,609 | 5,268 | 2,603 | 100.0 | 99.3 | 0.35 | 78.4 |
| 13 | 94,265 | 0 | 102 | 24 | 70.1 | 1.2 | 82.13 | 60.8 |
| 14 | 95,119 | 0 | 3,611 | 3,291 | 79.6 | 28.2 | 82.71 | 66.8 |
| 15 | 98,807 | 0 | 44 | 1 | *125.7* | *0.5* | 86.05 | 87.5 |
| 16 | 98,963 | 0 | **19,546** | 19,292 | **98.5** | 68.6 | 86.23 | 73.7 |
| 17 | 118,911 | 0 | **20,185** | 19,813 | **88.8** | 60.8 | 104.67 | 68.4 |
| 18 | 139,217 | 0 | 179 | 80 | 86.6 | 1.4 | 123.76 | 73.5 |
| 19 | **140,869** | 0 | 1,377 | 610 | 70.4 | 9.5 | 125.42 | 65.4 |

**Decode across the session: `63.8–125.7 tok/s`, median `86.6`, mean `88.0`.** Not a benchmark
script — one user prompt, one file, and the agent reading, editing and re-running its own checks.

| | Wave 8.2 (§9.16 Suite D, `85.7 %` VRAM) | **Wave 8.3 (`96.0 %` VRAM)** | Δ |
|---|---:|---:|---:|
| decode median | `68.7` | **`86.6`** | **`+26.1 %`** |
| decode mean | `71.1` | **`88.0`** | **`+23.8 %`** |
| decode range | `60.7–85.7` | **`63.8–125.7`** | — |
| best warm turn | `85.7` / `76.7` e2e at `82,878` ctx | **`125.2` / `124.1` e2e** at `83,766` ctx | — |
| real refactor turns | `82.6` (Suite C, `68.2 %` accept) | **`91.6` / `98.5` / `88.8`** | — |
| accept, range | `62.9–72.0 %` | `60.8–87.5 %` | — |
| top of the range | `85.7` decode | `125.7` decode | — |

**Quote turn 9, not turn 15.** Turn 9 arrived with `83,747` of its `83,766` prompt tokens still
resident — `19` new tokens, **`0.19 s`** of prefill — and then produced `3,513` tokens at **`125.2
tok/s` decode / `124.1 tok/s` output end-to-end** on `86.3 %` acceptance, the whole reply inside
`28.3 s`. That is the peak *sustained* number: a real prompt, real output length, no asterisk. Turn 15
prints a higher decode rate (`125.7`) on **`44` output tokens** behind an `86.05 s` prefill (`0.5 tok/s`
e2e) and rests on `40` draft tokens — a curiosity, not a capability.

**The refactor turns are the workload, and they moved.** Turns 7, 16 and 17 carried `19,417` /
`19,546` / `20,185` tokens out at `62,948` / `98,963` / `118,911` tokens of context: **`91.6` / `98.5` /
`88.8 tok/s`** decode at `72.9` / `73.7` / `68.4 %` accept, against **`82.6 tok/s`** for the same
`vision_gate.py` refactor on Wave 8.2 (§9.16 Suite C). Every one of the three paid a full re-prefill
(`reused 0`, `53.7` / `86.2` / `104.7 s`), and still finished the file. Decode does not decay with
context here — the longest turn of the session is faster than the shortest.

**Why the probes moved `+0.1–2.5 %` and Pi moved `+26.1 %`.** It looks contradictory and it is not.
The `s1`/`s2` probes are 2k and 4k prompts: at `85.7 %` placement the working set those prompts touch
already fit on the card, so moving the last `14.3 %` of expert bytes into VRAM had nothing left to
fetch — and the `s6` 16k cell even lost `5.1 %` because its KV now competes with a larger pool of
resident experts. A 19-turn agent session is a different object. It pushed `1,271,117` fresh prompt
tokens through the engine on top of `263,249` reused, walked context from `25,378` to `140,869`, and
its routing spread across all `9,240` experts instead of a 2k prompt's narrow slice. At that depth the
`411` experts and **`287 MiB`** that used to sit in pinned host RAM were being re-fetched over PCIe
turn after turn; putting them on the card is where the `+26.1 %` comes from. Read the probes as
"placement does not help short traffic" and the session as "at 25K–141K of real context it is the only
thing that mattered". Both are true, and only one of them is the workload this repo exists for.

**What is still not good, in the same session.** `reused` hit on **`5` of `19`** turns, and **`57.1 %`
of the wall clock — `1,109.4` of `1,944.1 s` — went into prefill**: one resident slot, and the agent's
own `read`s and `edit`s kept invalidating the KV prefix, so most turns re-read a `54K–141K` prompt from
scratch. Output end-to-end is therefore **median `13.5`, mean `29.7` tok/s**, touching `124.1` only on
the turn that resumed. Turns 7, 16 and 17 burned `16,552` / `19,292` / `19,813` reasoning tokens, and
across the session `65,527` of the `76,516` generated tokens (**`85.6 %`**) were reasoning rather than
code — the §9.16 loop shape, but finishing: all three ended `toolUse`, none truncated. Health held:
`0` OOM, `0` Xid, `0` NVRM lines in `sudo dmesg -T` for the session hour, engine pid unchanged
`20:36:19` → `21:44`, container `restarts=0`, card at `12,100 / 12,288 MiB` and `57 C` afterwards. The
last OOM on this host is `18:50:26` (an older `llama-server`) and the last `Xid` is `Dec 12 14:55`,
both outside this window.

Raw artifacts: `wave83-pi-session.{json,csv}` plus the `parse.py` that produced them,
`docker-llama-swap-ts.log` (access log, used to confirm sub-second completions) and `dmesg-full.txt`,
captured beside the session. Reproducing the extract needs the `-wal` as well as the database: the main
file was checkpointed at `20:36` and every session row lives in the WAL.

#### Verification

| harness | result |
|---|---|
| [`tests/test_vision_ondemand.cpp`](../tests/test_vision_ondemand.cpp) — lease arithmetic, borrow/release, partial take, map failure, exception unwind, sequential requests | **`421/421` PASS**, `0` failures, no card needed |
| [`tests/test_sampled_spec_pq.cpp`](../tests/test_sampled_spec_pq.cpp) — exactness, edge cases, elastic KV | **`113/113`** on this box (`g++ -O2 -std=c++20`); **`112/113`** with **GCC 14.2** on Skynet |
| the one GCC 14.2 failure | `temp 0.6 flat top_p 0.95` chi-squared, `p = 0.033298` against `p > 0.05` — a Monte Carlo seed, not the algebra: `-O2 -ffp-contract=off`, `-O1` and `-O2 -fno-fast-math` all reproduce **`p = 0.033298, 113 checks, 1 failed`** identically |
| live decode | `0` `Xid`, `0` OOM, `0` engine restarts across the whole run |
| real 19-turn Pi session | `19/19` HTTP `200`, empty `error_msg`, `0` OOM, `0` Xid in `sudo dmesg -T`, `restarts=0`, `1,944.1 s` of requests |

#### What shipped

`config/strata-compact-256k-dflash2.json` now points at `strata-wave83/strata-q4-lite` with
`--vision-reserve-mib 0 --vision-ondemand`, and [`config/llama-swap.yaml`](../config/llama-swap.yaml)
carries `STRATA_VISION_ONDEMAND=1` on the 256k profile next to the wave-8.1 A3 tuning variables. The
wave-8.1 build stays installed beside it as the rollback. The one deployment decision that did **not**
go this way is the 1M profile: §9.17's Gate 2 re-test ran L0xRE v0.1.8.1 inside the gateway on a clean
`/tmp`, watched it pass the vision gate and then fall to `1.31 tok/s` under repeated traffic on a
25.9 GB working set, and rolled `qwen4-gsq-1m` back to `llama.cpp` (`39.9 tok/s`, `52 s` load).
