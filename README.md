# Qwen4-35B-A3B on one RTX 3060 12 GB — 256k context, 144.6 tok/s

A 35B-A3B Mixture-of-Experts model served at **262,144 tokens of context on a single 12 GB consumer
GPU**, with real multimodal vision, real tool calling, lossless sampled speculative decoding, and a
1M-token fallback behind the same endpoint — on a host with 16 GB of RAM and **0 B of swap**. Every
figure is a measured median with its conditions attached, linked to the experiment that produced it.

## Wave 8.1 A3 — what is live

| What | Number | Exact conditions |
|---|---|---|
| Sampled code-edit decode | **144.6 ± 8.9 tok/s** | 4k code refactor at `temp 1.0`, same binary, arm `A3` vs the `118.8` switch-off control (`+21.7 %`); live through the gateway `130.3–144.2 tok/s` with **90.3–94.1 %** real draft acceptance |
| Greedy decode | **104.6 tok/s** | `temp 0.0`, **1,928**-token prompt, full **262,144** window allocated. Same profile at **234,844** input tokens: `57.41 tok/s` behind a `250.14 s` TTFT |
| Sampled agentic thinking | **65–70 tok/s** | arm `A3` probes: `70.2` at `t 0.6`, `65.4` at `t 1.0`, `66.4` at 16k `t 1.0`; real acceptance **67.5–73.5 %** on the 1.0 agent probe |
| Prefill | **1,221–1,298 tok/s** | `--chunk 512`, 2k/4k probes, peak `1,302.6`; **+14–21 %** over wave 7's `1,068.9` |
| Thinking wrap-up | **15.3 s → 1.4 s** | 17.8k follow-up through `llama-swap`, native `hold=N:ID` + `RESUME 17658` (`10.9×`). On the engine's own protocol: `14,035.8 ms → 112.0 ms` at 16K |
| Objective quality | **16/18** | `7/8` hard battery, `5/6` coding `pass@1`, `4/4` tool-calling contract. Needle **PASS at 100k and 200k**, real 400×200 PNG **vision PASS**, `6_logic` `3/3` |
| Verification | **105/105, 0 Xid, 0 OOM** | C++ exactness harness `g++ -O2 -std=c++20` (no GPU), GPU counter `0` before and after the wave |
| Expert placement | **85.9 %** of expert bytes | `8,794 MiB` on card vs `1,446 MiB` in pinned host (`219 of 255` ranks). Wave 7 was `95.7 %` — see `--chunk 512` below |
| PLE table | **10.7 GiB, stays on the drive** | `engram-IQ4_NL` per-layer-embedding table, kept off-RAM by `--ram-reserve-mib 8192` |
| VRAM free under load | **295–337 MiB** | NVML minimum across decode *and* a real vision call; `~217 MiB` idle with a 4k code context resident |

Two profiles are served by one `llama-swap` on `:11434`. `qwen4-gsq-256k` is resident (`ttl: 0`,
preloaded); `qwen4-gsq-1m` is the long-context fallback, still `llama.cpp` (`-ub 16 --no-op-offload
--moe-cache-mib 448`, `ttl: 300`), because at 1M the `q4_0` KV cache alone is `9448 MiB` and there is
nothing left to trade — `39.9 tok/s` standalone ([§8](benchmarks/results.md)), `6–13` through the
gateway with a cold load ([§9.8](benchmarks/results.md)).

## How we got here

Six waves, each one an experiment that answered the previous wave's failure.

| # | Wave | Engine | Headline | What actually changed | Log |
|---|---|---|---|---|---|
| 1 | 1M baseline | `llama.cpp`, static `-ot`, no cache | **30.2 tok/s** greedy | the recipe this whole repo replaces | [§1](benchmarks/results.md) |
| 2 | `llama.cpp` profiles | dynamic MoE cache + MTP at 256k | **84.9 / 67.0 / 39.9 tok/s** (256k / 512k / 1M) | `--moe-cache-mib` LRU expert cache beats static layer offload by 4–9× per MiB | [§5](benchmarks/results.md) [§8](benchmarks/results.md) |
| 3 | Wave 6a | Strata, **4 slots × 128k** | `61.6–68.5` single, **`12.4` aggregate at c=4** (session median `~10.6`) | 4 slots under real traffic: no CUDA graphs, `1,236.5 MiB` mixers arena, no expert dedup below `B=8` | [§9.9](benchmarks/results.md) [§9.11](benchmarks/results.md) |
| 4 | Wave 6b | Strata, **2 slots × 128k**, EXACT | `61.67` single @ 2k, **`14.8` aggregate at c=4**, `96.1 %` experts | arena down to `370.8 MiB`, freed MiB turned into experts | [§9.11](benchmarks/results.md) |
| 5 | Wave 7 | Strata, **1 slot × 262,144** + DFlash2, FAST | **`104.63` @ 2k**, `76.31` @ 117k, `57.41` @ 235k, `95.7 %` experts, real vision, `16/18` | `--ram-reserve-mib 8192` unlocked `--parallel 1`, which DFlash2 required | [§9.12](benchmarks/results.md) |
| 6 | **Wave 8.1 A3** | + lossless sampled PQ, `--chunk 512`, native `hold`/`RESUME` | **`144.6` code at `t 1.0`**, prefill `1,221–1,298`, `RESUME` `15.3 s → 1.4 s`, `85.9 %` experts | suffix index at `ctx ≥ 6` + selector-scored top-16 PQ on the sampled path | [§9.15](benchmarks/results.md) |

## Why these architectural decisions (and what failed)

### Why `--parallel 1`, not 2 and never 4

Slots are the most expensive thing you can buy on a 12 GB card, and the wave-6 measurements are why.

* **Multi-slot batching loses every optimisation that matters.** Rows from different slots are
  stepped as one plain batch with **no CUDA-graph replay**, mixer arithmetic is per row rather than
  per batch, and the mixers arena scales with slot count: **`1,236.5 MiB` at 4 slots → `370.8` at 2
  → `242.5` at 1**. Every MiB of arena is a MiB of expert weights you cannot place.
* **Expert deduplication does not engage below `B=8`.** Four rows routing into overlapping experts
  are fetched four times instead of once, so the read amplification you were trying to amortise is
  still there; sampled PCIe RX hit **10.5 GB/s** (median 1.2) on the zero-copy path, and a prefill
  row blocks the decode rows in the other slots, so interleaving degenerates into serialisation.
* **The aggregate numbers are the verdict.** Four slots served `c=4` at **`12.4 tok/s`** aggregate
  (`~10.6` session median); two slots reached **`14.8`**. One slot with DFlash2 serves two 7.7k
  streams at **`85.72 + 89.41 = 175.1 tok/s`** summed, and a single stream at `104.63`
  ([§9.11](benchmarks/results.md), [§9.12](benchmarks/results.md)).
* **DFlash2 requires `--parallel 1`** — the drafter wants the slot to itself and rejects
  `--parallel > 1`, so one slot is a precondition for the decode win, not a preference.
* **`--ram-reserve-mib 8192` is what makes one slot survivable.** With a single slot the engine's
  derived RAM budget grows large enough that it stops declining and maps the **10.7 GiB PLE table
  into host RAM**; on a 15.6 GiB / 0-swap host the kernel kills it before it reports ready
  (`anon-rss 1.4 GiB, file-rss 6.8 GiB`). The reserve keeps the table on the drive
  (`PLE table: stays on the drive`) and the host alive.

The honest trade-off: **exactly one resident KV/GDN session.** A second long conversation
re-prefills instead of resuming, and with `--chunk 512` that costs `~1,250 tok/s` of prefill — around
`20 s` for a 25k-token prompt. For one session at a time that is invisible; for many concurrent long
sessions, put a queue in front of the endpoint rather than adding slots.

### Why 256 QAT experts, not pruning and not 1-bit

* The served `Compact.strata` carries **256 experts** trained with QAT. Its `llama.cpp` sibling GGUF
  is `14.47 GiB` at `IQ3_XXS` on the expert tensors — roughly **`~3.4` bits per weight**, i.e. a
  near-lossless placement at **`6.18 ± 0.18` WikiText-2 PPL**.
* **Pruning is not the shortcut it looks like.** A REAP-128 build — half the experts, **`4.37` bpw**,
  i.e. *more* bits per weight than the shipped model — measures **`13.66 ± 0.47` PPL against
  `6.18 ± 0.18`, `2.21×` worse**, and coding collapses from `5/6` to **`3/6`** at 128k and **`2/6`**
  at 256k. Both GGUFs were measured under `llama.cpp perplexity` (`n_ctx 512`, 30 chunks, identical
  PLE). Recall and tool calling held at `2/2` and `4/4` — which is exactly why a speed-or-tools-only
  benchmark would have shipped the pruned model.
* **Disclosure that belongs in the same paragraph:** those PPL rows compare the two GGUF files, not
  the served `Compact.strata` bytes. They are valid for "pruning costs capacity that bits do not buy
  back"; they are not a perplexity of the deployed artifact, which is graded **`16/18`** on the
  objective battery.

### Why `FAST` (`STRATA_NV_Q4=1`) and not `EXACT`

On `sm_86`, `STRATA_NV_Q4_EXACT=1` turns off **both** optimisations the decoder depends on:
`win_tc_on` — the `m16n8k32` Tensor Cores the DFlash2 verify pass runs on — and `lru_on`, the VRAM
LRU that keeps host-resident experts hot. That is **`104.6 → 66.2 tok/s` at 2k (`−37 %`)**, draft
acceptance `0.65 → 0.5125`, and placement `90.1 % → 95.7 %`. It does not even buy quality: the
objective battery scores **`6/8` in EXACT against `7/8` in FAST**. `FAST` is shipped.

### Why Wave 8.1 — and what was dropped

Wave 8 asked whether a drafter can help when `temp > 0`, where a greedy-clone drafter stops
predicting the sampler's own draws. Wave 8.1 says yes, with the **exact** rule: proposals are drawn
from a selector-scored top-16 `q` and accepted with `min(1, p/q)`, so the emitted text still follows
`p`.

* **Lossless `PQ_SEL` + suffix index at `ctx ≥ 6` is the win: `118.8 → 144.6 tok/s`, `+21.7 %`**, with
  zero distribution bias — **`105/105` unit checks**, exact-law TV distance `9.8e-17 – 1.3e-16`
  across six sampling configurations, not a Monte Carlo approximation.
* **`--chunk 512` trades placement for prefill.** Prefill gains `+14–21 %`; the extra activation
  workspace comes out of the expert pool, so placement drops **`95.7 % → 85.9 %`** (`8,794` of the
  expert MiB on card, `1,446` pinned in host). That is the one number that moved the wrong way.
* **Native `hold=N:ID` + `RESUME` removes a whole re-prefill.** The thinking budget is now an engine
  state machine instead of a server-side second pass, so a wrap-up continues from resident state:
  `14,035.8 ms → 112.0 ms` at 16K on the engine protocol, `15.3 s → 1.4 s` live.
* **The acceptance percentage was a denominator bug.** Strata's stock counter divided by
  `rounds × (N_max − 1)`, inflating it 3–4× and printing `16–26 %` on `temp 1.0` traffic. Against
  what was actually offered, the same traffic is `90.3–94.1 %` on the code probe and `67.2 → 73.5 %`
  on the agent probe. Any acceptance number from a pre-8.1 build is not comparable.
* **Dropped on evidence:** `MTP` (`drafts_offered: 0` at `temperature 0.7` *and* `0`; its `2,159 MiB`
  reserve cost 21 points of expert placement and 8–18 tok/s of decode), `--ple-cache-mib` (the fork
  silently disables it above 512 MiB, and where it allocates, `c=4` decode drops `~40 %`),
  `conversation_cache` and `--suffix-draft` (discarded by the launcher; `--conversation-cache-mib` is
  accepted and ignored — `requests_reused: 0` over 104k prompt tokens), `--spec-draft-n-max 2` (3
  tok/s faster greedy, worse on every sampled arm), and static `-ot` layer offload in general
  (`24.9 tok/s` at 512k, the thing this repo replaced).
  `STRATA_BW_Q4_DF2_CHAIN=0` and `STRATA_Q4_SPEC_GPU=0` stay set: one block instead of a 7-token
  chain, and the bit-exact host sampler the proof rests on.

### Vision floor, and the honest comparison against 128 GiB of unified memory

* **`--vision-reserve-mib 768` is a floor, not a guarantee.** At the wave-6 value of `380` the
  picture forward dies inside `gdn_run(conv)` at 262144; `640` passes with only `187 MiB` left, so
  `768` is what survives a picture *plus* a long prompt — `315–337 MiB` free across the live call,
  GPU encode in `1.70 s`. After a 17.5k `RESUME` the grown KV eats that headroom and the same call
  falls back to the **CPU encoder** (`cudaMalloc … out of memory`), still answering `Red / Blue /
  3060` in `5.3 s`.
* **Against a 128 GiB Strix Halo APU it is `16/18` vs `18/18`.** This card is `1.6–2.0×` faster on
  single-stream prose (`106.3` vs `52.3` at 2k, `86.0` vs `51.8` at 16k) on `12.4 GB` of VRAM
  against `47.3 GB` of RAM; the 128 GiB box keeps prefill (`1,960` vs `1,042 tok/s`) and 1,024-token
  code edits (`122.2` vs `66.8`) on a `96.4 %` acceptance drafter, and solves the two tasks this one
  misses. Verdict in [§9.14](benchmarks/results.md).

## Quickstart: reproduce Wave 8.1 A3 in 5 steps

### Step 1 — Hardware floor

| Resource | Minimum | What this was measured on | Why |
|---|---|---|---|
| GPU | **12 GB NVIDIA, `sm_86`+** | RTX 3060 12 GB (GA106) | holds KV + expert pool + vision reserve at 262,144 |
| RAM | **16 GB, 0 swap** | 15.6 GiB DDR5 | the PLE table must stay on disk; host RAM holds pinned experts |
| Disk | **~30 GB local NVMe/SSD** | local SSD, bind-mounted | the PLE is faulted in fine-grained random reads — **never NFS** |

`sm_86` is not cosmetic: `FAST` mode exists because `win_tc` (`m16n8k32`) is available there. Size
the disk generously — the PLE table alone is 10.7 GiB, and the 1M fallback adds a 14.47 GiB GGUF.

### Step 2 — Model and drafter files

Exact paths from [`config/strata-compact-256k-dflash2.json`](config/strata-compact-256k-dflash2.json)
— these files are not distributed in this repo:

```
/models-cache/qwen4-strata/
├── Qwen4-35B-A3B-Compact.strata                  the 256 QAT-expert serving artifact
├── Qwen4-35B-A3B-PLE-Q4.gguf                     10.7 GiB engram-IQ4_NL PLE table (--ple-gguf)
├── Qwen4-35B-A3B-Vision.strata                   vision bundle (--vision)
└── data/packs/qwen4-35b-a3b-compact/tokenizer    tokenizer dir
/models-cache/dflash2/
└── qwen4-35b-a3b-dflash2.q4_0-selq4.pack         DFlash2 drafter, q4_0-selq4 pack
```

The 1M fallback additionally needs the `llama.cpp` lineage —
`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf` (14.47 GiB) and
`engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`; exact flags in
[`docs/legacy-llamacpp.md`](docs/legacy-llamacpp.md).

### Step 3 — Build the engine and prove the sampler is lossless

```bash
git clone <Niko1221/Strata checkout> && cd Strata
git checkout 7db50583
git apply /path/to/patches/strata-wave81.patch      # 7 files, +703/−122, applies clean
cmake -B build -DQ4LITE_CUDA_ARCH=86 -DQ4LITE_BW_Q4=ON
cmake --build build -j                                 # nvcc 12.4.131 -> strata-q4-lite 0.1.78
strata-q4-lite --version        # 0.1.78: vision=1 mtp=1 loop=1 parallel=1 serve=1 dflash2=1
```

The exactness proof needs neither the engine nor a GPU:

```bash
g++ -O2 -std=c++20 tests/test_sampled_spec_pq.cpp -o /tmp/pq && /tmp/pq
# 105 checks, 0 failed
```

### Step 4 — Launch with the shipped config

Start `llama-swap` with [`config/llama-swap.yaml`](config/llama-swap.yaml) (it launches the Strata
control, which reads [`config/strata-compact-256k-dflash2.json`](config/strata-compact-256k-dflash2.json)),
then set the twelve env entries from that file. Two of them are not optional:

* **`STRATA_INSTALL_DIR=/tmp/strata-install`** — the control resolves its data folder through the
  install root; if that root is read-only, the DFlash2 planner dies in `tuned_path(None)`.
* **`LD_LIBRARY_PATH=<strata build dir>:<cuda-12 runtime dir>`** — the engine links
  `libcudart.so.12`, which stock CUDA-13 images do not ship; without it the control starts the
  engine **without the picture reader** and vision disappears silently instead of failing.

The seven tuning switches, all measured in the A/B matrix: `STRATA_NV_Q4=1`,
`STRATA_BW_Q4_SAMPLED_SUFFIX=1`, `STRATA_BW_Q4_SAMPLED_SUFFIX_MIN_CTX=6`,
`STRATA_BW_Q4_SAMPLED_PQ=1`, `STRATA_BW_Q4_SAMPLED_PQ_SEL=1`, `STRATA_BW_Q4_DF2_CHAIN=0`,
`STRATA_Q4_SPEC_GPU=0`.

```bash
curl -s http://127.0.0.1:11434/v1/models | jq -r '.data[].id'   # qwen4-gsq-256k  qwen4-gsq-1m
```

Agents should send **`max_completion_tokens: 32768`** and bound cost with the prompt: a tight
`max_tokens` does not just truncate, it fires the thinking wrap-up and doubles the prefill on long
prompts (`36 s → 54 s` at 16k in [§9.13](benchmarks/results.md)).

### Step 5 — Verify with the bundled harnesses

Every number in this README can be re-derived against your own endpoint:

```bash
# speed ladder + needle + coding pass@1 + tool contract
python3 benchmarks/wave7_shootout.py --name mine --base-url http://127.0.0.1:11434 \
    --model qwen4-gsq-256k --max-ctx 262144 \
    --metrics-url http://127.0.0.1:11434/upstream/qwen4-gsq-256k/metrics
# the eight objectively graded battery tasks
python3 benchmarks/quality_battery.py --base-url http://127.0.0.1:11434 --model qwen4-gsq-256k
# the real picture gate: it draws the 400x200 card in memory, no blob to trust
python3 benchmarks/vision_gate.py --base-url http://127.0.0.1:11434 --model qwen4-gsq-256k
# no endpoint needed: prove the harness references are satisfiable first
python3 benchmarks/wave7_shootout.py --self-check && python3 benchmarks/quality_battery.py --self-check
```

## Repository layout

| Path | What it is |
|---|---|
| [`benchmarks/results.md`](benchmarks/results.md) | the immutable experiment log, §1–§9.15: every table, rejected arm and OOM case |
| [`benchmarks/wave7_shootout.py`](benchmarks/wave7_shootout.py) | speed ladder, needle recall, coding `pass@1`, tool-calling contract; `--self-check` |
| [`benchmarks/quality_battery.py`](benchmarks/quality_battery.py) | the eight graded tasks, graded by execution not by reading prose; `--self-check` |
| [`benchmarks/vision_gate.py`](benchmarks/vision_gate.py) | the real picture gate; generates its own PNG |
| [`config/llama-swap.yaml`](config/llama-swap.yaml) | the live gateway config: both profiles, env, rollback notes |
| [`config/strata-compact-256k-dflash2.json`](config/strata-compact-256k-dflash2.json) | the tuned Strata run config: `--max-ctx 262144`, `--kv q4_0`, reserves, DFlash2 pack |
| [`patches/strata-wave81.patch`](patches/strata-wave81.patch) | the wave-8.1 engine patch, `7 files, +703/−122`, `sha256 ce0e8dfe…`, applies to `7db50583` |
| [`tests/test_sampled_spec_pq.cpp`](tests/test_sampled_spec_pq.cpp) | the exactness + edge-case harness, `105` checks, plain `g++`, no GPU |
| [`docs/legacy-llamacpp.md`](docs/legacy-llamacpp.md) | the older `llama.cpp` 256k/512k/1M recipes, fork-only flags, and the **VRAM sizing formula**; still the home of the `qwen4-gsq-1m` fallback |
| [`LICENSE`](LICENSE) | MIT |

## Reading the numbers honestly

* Decode is `(completion_tokens − 1) / (end − ttft)` on client deltas, engine-timed where stated;
  medians of `n ≥ 4` samples per arm after one discarded warm-up. Prefill is the engine's own `pp`.
* Quote the rung and the temperature with every figure. `104.6` is greedy at a **1.9k** prompt with
  the full window allocated; `57.41` is the same profile at **234.8k**; `144.6` is a 4k code edit at
  `temp 1.0`.
* The context ladder's prompts are synthetic archive text — right for prefill/decode versus context
  length, useless for judging prose. Prose judgement rests on the graded harnesses.
* The `§9.14` prose comparison is length-sensitive on both machines (the APU box's replies stop at
  ~55 tokens while its code row runs to 1,024), so those cells compare drafting setups as much as
  machines. The four methodological disclosures — including the PPL caveat above — are written out
  in [§9.15](benchmarks/results.md) rather than left for a reader to infer.

MIT — see [LICENSE](LICENSE).
