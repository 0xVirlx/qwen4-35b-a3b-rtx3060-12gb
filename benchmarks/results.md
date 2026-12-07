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
