# Qwen4-35B-A3B on one RTX 3060 12 GB — 256k context, 86.6 tok/s median on real agent sessions

A 35B-A3B Mixture-of-Experts model served at **262,144 tokens of context on a single 12 GB consumer
GPU**, with real multimodal vision, real tool calling, lossless sampled speculative decoding, and a
1M-token fallback behind the same endpoint — on a host with 16 GB of RAM and **0 B of swap**.

The numbers below are not harness prompts. They come from a real terminal agent (`Pi`) doing real work
against the live endpoint, because that is the only measurement that survived contact with production
— [§9.16](benchmarks/results.md) has the details, including the crash a synthetic ladder missed, and
[§9.18](benchmarks/results.md) has the 19-turn session that moved the median from `68.7` to
**`86.6 tok/s`** once `96.0 %` of the experts were in VRAM instead of `85.7 %`.

## What a real agent actually gets

| Workload | What was measured | Conditions |
|---|---|---|
| **Real 19-turn production session** | **`86.6 tok/s` median decode**, mean `88.0`, range **`63.8–125.7`** | one real Pi session, 25.4K → **140.9K** tokens of context, `medium` effort, 19 requests, `18 toolUse` + `1 stop`; the work was a real refactor of `vision_gate.py` (`+124/−7`) that passed its own `--self-check` `3/3` |
| **Peak sustained, real prompt** | **`125.2` decode / `124.1` output e2e** | 83,766-token prompt, **83,747** reused, `19` new tokens → **`0.19 s`** prefill, 3,513 out, `86.3 %` accept |
| **Real refactor turns** | **`88.8 / 91.6 / 98.5 tok/s`** | 19.4K–20.2K tokens out at 63K–119K of context, `68.4–73.7 %` accept — the same `vision_gate.py` refactor measured `82.6` on Wave 8.2 |
| **Real 12-turn session (Wave 8.2)** | `68.7 tok/s` median, mean `71.1`, range `60.7–85.7` | 4.5K → 82,878 of context, 12 requests, all `stop` — the baseline the `+26.1 %` is measured against ([§9.16](benchmarks/results.md)) |
| **3-turn edit + test session (Wave 8.2)** | **`67–82 tok/s` decode**, `0.89 s` warm prefill | 588 new prompt tokens on **125,993 reused** — the agent re-read its own file and the engine resumed |
| **Warm resume** | **`15.3 s → 1.4 s`** | 17.8k follow-up through `llama-swap`, native `hold` + `RESUME 17658` (`10.9×`) |

**The cost, in the same breath.** There is **one** resident session, and `reused` hit on only **`5` of
`19`** turns in that session: **`57.1 %` of the wall clock — `1,109.4` of `1,944.1 s` — went into
prefill**, so output end-to-end is **median `13.5 tok/s`**, with the `124.1` peak reserved for the turn
that resumed. Alternate between two long Pi conversations and `reused` drops to 0 on nearly every turn,
each paying a **19–125 s** re-prefill. That is the trade, not a footnote. One agent: fast. Two agents
taking turns: put a queue in front of the endpoint.

## Headline numbers, each with its rung and its temperature

| What | Number | Exact conditions |
|---|---|---|
| Real agent decode | **`63.8–125.7 tok/s`** | median `86.6`, mean `88.0` over a real 19-turn Pi session at 25.4K–141K of context, Wave 8.3. **The number to trust** |
| Real-agent placement effect | **`+26.1 %` median decode** | the same Pi workload at `85.7 %` vs `96.0 %` of expert bytes in VRAM: `68.7 → 86.6`. The 2k/4k probes moved only `+0.1–2.5 %`, because their hot set already fit on the card ([§9.18](benchmarks/results.md)) |
| Sampled **whole-file rewrite** | **`145.4 tok/s`** (peak `158.5`) | 4k code prompt at `temp 1.0`, arm `A3` vs the `118.8` switch-off control (`+21.7 %`). The reply rewrites the whole file, so the suffix index copies long runs of the input — **a rewrite benchmark, not a general decode rate** |
| **Deterministic** decode | **`104.6 tok/s`** | `temp 0.0`, **1,928**-token prompt, full **262,144** window allocated. Same profile at **234,844** input tokens: `57.41 tok/s` behind a `250.14 s` TTFT |
| Sampled agentic thinking | `63–70 tok/s` | arm `A3` probes: `70.2` at `t 0.6`, `65.4` at `t 1.0`, `63.0` at 16k `t 1.0` (wave 8.3, `−5.1 %` on that cell) |
| Prefill | **`1,221–1,298 tok/s`** | `--chunk 512`, 2k/4k probes, peak `1,302.6`; **+14–21 %** over wave 7's `1,068.9` |
| Objective quality | **`16/18`** | `7/8` hard battery, `5/6` coding `pass@1`, `4/4` tool-calling contract. Needle **PASS at 100k and 200k**, real 400×200 PNG **vision PASS**, `6_logic` `3/3` |
| Verification | **`113/113` and `421/421`, 0 Xid, 0 OOM** | C++ exactness and vision-lease harnesses, `g++ -O2 -std=c++20` (no GPU), GPU counter `0` before and after |
| Expert placement | **`96.0 %`** of expert bytes | `7,902 MiB` of `8,189` on the card, floor `793 MiB`, `411` of `9,240` experts left pinned. Wave 8.2 was `85.7 %`: the `--vision-reserve-mib 768` floor became an on-demand lease |
| PLE table | **`10.7 GiB`, stays on the drive** | `engram-IQ4_NL` per-layer-embedding table, kept off-RAM by `--ram-reserve-mib 8192` |
| VRAM free under load | **`171–309 MiB`** | NVML minimum across decode *and* a real vision call, cold and after a `17.7k`-token prompt; the picture lease borrows `436` chunks and returns all `436` |

Two profiles are served by one `llama-swap` on `:11434`. `qwen4-gsq-256k` is resident (`ttl: 0`,
preloaded); `qwen4-gsq-1m` is the long-context fallback, still `llama.cpp` (`-ub 16 --no-op-offload
--moe-cache-mib 448`, `ttl: 300`), because at 1M the `q4_0` KV cache alone is `9448 MiB` and there is
nothing left to trade — `39.9 tok/s` standalone ([§8](benchmarks/results.md)), `6–13` through the
gateway with a cold load ([§9.8](benchmarks/results.md)). An independent 1M engine was measured against
it on this box (L0xRE-Runtime v0.1.8.1, [§9.17](benchmarks/results.md)) and did not ship: `16/18` vs
`16/18` quality, `+32 %`/`+52 %` long prefill, needle PASS at 350K and 500K once `4.13 GiB` of stale
tmpfs was deleted — and `1.31 tok/s` inside `llama-swap` under repeated traffic, on a 25.9 GB working
set against 15.6 GiB of RAM.

## Sampling (`temp`) and thinking (`effort`) are different knobs

The headline speeds sit an octave apart because they measure three different things:

* **`temp 0.0` — the model always takes its most likely token.** Nothing to speculate against, so you
  measure the plain engine rate: **`104.6 tok/s`**. Deterministic and repeatable.
* **`temp 1.0` — the model draws from a distribution.** Here the sampled-path drafter earns its keep
  (`PQ_SEL` + suffix index, exact `min(1, p/q)` acceptance): **`145.4 tok/s`** on a whole-file rewrite,
  where the suffix index can copy long runs of the input back. It is a *rewrite* number and will not
  repeat on fresh prose.
* **`effort` — how much thinking the model may do first.** Long reasoning runs are high-entropy and
  drafter-hostile, so real agent traffic with thinking on lands at **`64–126 tok/s`** (median
  `86.6`), not 145.4.
  Effort changes wall time far more than it changes decode rate.

`104.6` is greedy, `145.4` is a sampled rewrite with copy-friendly structure, `63.8–125.7` (median
`86.6` over 19 real turns) is a real agent thinking and editing. The last one is what you will see.

## What this replaces (and what it does not)

**It genuinely replaces fast and mid-tier cloud models** — Claude Haiku, MiMo, `mini`-class — for
daily coding edits, terminal agents like Pi, `4/4` tool calling, `200K`+ of private context (needle
PASS at 197,022 tokens), and real vision, at **`$0` per token** with nothing leaving the box.

**It cannot replace frontier models** — `GPT-6.3 Astra`, `Claude Opus`/`Sonnet` — and this repo will
not pretend otherwise. **Hard architecture decisions and adversarial audits** want more reasoning
capacity than a 35B MoE has, and no amount of 12 GB of VRAM fixes that. **Ambiguous debugging** is
where you feel the gap: a structured question ("add flag X, run `--help`, keep the flags") is
excellent, but "review this file, tell me what is wrong" can spend **~24.6k reasoning tokens** getting
there ([§9.16](benchmarks/results.md)), and with thinking `off` it can loop in the tool channel
instead. The engine's `reasoning_loop_recovery: "stop"` was tried and **reverted** — it truncates real
code reviews mid-reasoning, so the live config ships it `false`.

Use it for the work that is 90 % of a coding day; reach for a frontier model for the 10 % that is
genuinely hard.

## Wave 8.2 — the upstream elastic KV crash fix

The most important change in this repo's history, because it was a **live crash**, not a tuning delta:

* **10 of 44 real Pi requests** died with `dflash2: window logits D2H: an illegal memory access was
  encountered`, always at exact `--kv q4_0` 2 MiB chunk boundaries — `21,845`, `29,127`, `43,690`,
  `123,789` prompt tokens.
* **Root cause, upstream** in `engine/src/q4lite/q4_kv_elastic.cu`: QSA stores KV as
  `[page][head][4][dim]` (`288 B` per cell) and the pool was mapped as `cells × per_cell` — but head 1
  of a **partial** 4-token page lives past that, overrunning mapped VMM by up to **336 B**. **24
  boundary pages / 48 of 262,144 endpoints** were unsafe, and `cells_mapped()` claimed unaddressable
  cells on top of that.
* **Fix, two lines:** `((n + 3ull) & ~3ull) * per_cell + extra`, plus a conservative `cells_mapped()`
  that subtracts `extra` and rounds down to whole pages.
* **Verified:** **`113/113`** checks (the invariant holds on all 262,144 endpoints, all 48 unsafe
  endpoints covered); `git apply --check` clean on `7db50583`; and live decode crossing boundaries A
  (`21,825→21,872`), B (`29,105→29,152`), C (`43,669→43,716`) — **3/3 crossed in decode, 0 crashes, 0
  restarts, 0 `Xid`**.

The patch ships here: [`patches/strata-wave81.patch`](patches/strata-wave81.patch), **8 files,
+714/−124**, `sha256 7a4e6d87…`, applies to `7db50583`. The invariant is section 13 of
[`tests/test_sampled_spec_pq.cpp`](tests/test_sampled_spec_pq.cpp) — plain `g++`, no GPU.

## Wave 8.3 — on-demand vision, `96.0 %` of the experts in VRAM

The `--vision-reserve-mib 768` floor was this profile's most expensive habit: `768 MiB` of expert bytes
parked for a capability that is idle on almost every request. [§9.17](benchmarks/results.md) measured
the idea on somebody else's engine (`L0XRE_VISION_ONDEMAND=1`, `638 MiB` reclaimed per call);
[§9.18](benchmarks/results.md) is it implemented here.

* **A lease, not a reserve.** `--vision-ondemand` (`STRATA_VISION_ONDEMAND=1`) takes `1,082 MiB` of
  *addresses* from the elastic tier's `ChunkPool` at start-up — `0 MiB` of card — and a request that
  carries a picture borrows chunks from the same pool the experts live in, then gives them back:
  `borrowed=436 chunks (872 MiB), released=436`.
* **Placement `85.7 % → 96.0 %`:** `7,134 → 7,902 MiB` of `8,189`, floor `1,561 → 793 MiB`, only `411`
  of `9,240` experts left in pinned RAM. `99.9 %` of routed experts on the card over `674` rounds and
  **`0` drive reads**.
* **The post-`RESUME` CPU fallback is gone.** Fresh gate **PASS `4.837 s`** (`gpu_encode 0.09 s`, NVML
  min `309 MiB`); after `17,707` prompt tok + `1,600` out, **PASS `3.165 s`** at `1.11 s (gpu)`, NVML
  min `171 MiB`, `0 cudaMalloc OOM`, **`0 CPU fallback`** — that is the cell that used to answer on the
  CPU encoder in `5.3 s`.
* **Speed, honestly:** `s2` greedy code edit `134.3 → 137.6` (`+2.5 %`), `s3` sampled rewrite
  `144.6 → 145.4` (peak `158.5`, accept `94.0 %`), `s1` flat at `80.3`, and `s6` 16k sampled
  **`66.4 → 63.0` (`−5.1 %`)** — real, outside the `n3` spread, and disclosed rather than averaged away.
* **And it shows up in real traffic.** A 19-turn Pi session walked `25.4K → 140.9K` of context and
  decoded at **`86.6 tok/s` median (`88.0` mean, `63.8–125.7` range) against `68.7` on Wave 8.2 —
  `+26.1 %`**, peaking at **`125.2` decode / `124.1` output e2e** on a `83,766`-token prompt with
  `83,747` reused ([§9.18](benchmarks/results.md)). `5` of the `19` turns reused state; `57.1 %` of
  the wall clock was prefill, disclosed in the same table.

The patch ships here: [`patches/strata-wave83.patch`](patches/strata-wave83.patch), **14 files,
+1773/−152**, `sha256 542af4ac…`, applies to `7db50583`; the lease harness is
[`tests/test_vision_ondemand.cpp`](tests/test_vision_ondemand.cpp), **421 checks, 0 failed**.

## How we got here

Each wave answers the previous wave's failure, and each is logged in full in
[`benchmarks/results.md`](benchmarks/results.md). **Wave 1** was the `llama.cpp` + static `-ot` recipe
this repo replaces (`30.2 tok/s` greedy). **Wave 2** added a dynamic MoE cache and MTP at 256k
(`84.9 / 67.0 / 39.9` at 256k/512k/1M) — `--moe-cache-mib` beats static layer offload 4–9×
([§5](benchmarks/results.md), [§8](benchmarks/results.md)). **Waves 3–4** are Strata with 4 then 2 slots
at 128k: fast single-stream (`61.6–68.5`) but only **`12.4` / `14.8 tok/s` aggregate at `c=4`**
([§9.9](benchmarks/results.md), [§9.11](benchmarks/results.md)). **Wave 5** went to one 262,144 slot
with DFlash2 and FAST: **`104.63` @ 2k**, `76.31` @ 117k, `57.41` @ 235k, real vision, `16/18`
([§9.12](benchmarks/results.md)). **Wave 6 (8.1 A3)** added lossless sampled PQ, `--chunk 512` and
native `hold`/`RESUME`: **`144.6` whole-file rewrite**, prefill `1,221–1,298`, `RESUME`
`15.3 s → 1.4 s` ([§9.15](benchmarks/results.md)). **Wave 7 (8.2)** fixed the upstream elastic-KV crash
and switched to real Pi benchmarks: **`68.7` median decode over a real 12-turn session**, `82.6` on a
real refactor, **0 crashes** ([§9.16](benchmarks/results.md)). **Wave 8 (8.3)** traded the fixed vision
floor for an on-demand VMM lease: **`96.0 %`** of the experts in VRAM, `0` CPU fallback after a `17.7k`
prompt, one honest `−5.1 %` on the 16k sampled cell — and, on a real 19-turn session,
**`86.6` median decode against `68.7` (`+26.1 %`)** at 25K–141K of context
([§9.18](benchmarks/results.md)).

## Why these architectural decisions (and what failed)

### Why `--parallel 1`, not 2 and never 4

Slots are the most expensive thing you can buy on a 12 GB card, and the wave-6 measurements are why.

* **Multi-slot batching loses every optimisation that matters.** Rows from different slots are stepped
  as one plain batch with **no CUDA-graph replay**, mixer arithmetic is per row rather than per batch,
  and the mixers arena scales with slot count: **`1,236.5 MiB` at 4 slots → `370.8` at 2 → `242.5` at
  1**. Every MiB of arena is a MiB of expert weights you cannot place.
* **Expert deduplication does not engage below `B=8`.** Four rows routing into overlapping experts are
  fetched four times instead of once; sampled PCIe RX hit **10.5 GB/s** (median 1.2), and a prefill
  row blocks decode rows in the other slots, so interleaving degenerates into serialisation.
* **The aggregate numbers are the verdict.** Four slots served `c=4` at **`12.4 tok/s`** aggregate
  (`~10.6` session median); two slots reached **`14.8`**. One slot with DFlash2 decodes a single stream
  at **`~87 tok/s`** — and `85.72` / `89.41` are two *per-stream* rates from a 2-stream run that **do
  not add**: one slot serves them in turn, so wall-clock throughput is bounded by roughly one stream's
  rate, not twice it. That is still **6–7×** the multi-slot aggregate at `c=4` ([§9.11](benchmarks/results.md), [§9.12](benchmarks/results.md)).
* **DFlash2 requires `--parallel 1`** — the drafter wants the slot to itself, so one slot is a
  precondition for the decode win, not a preference.
* **`--ram-reserve-mib 8192` is what makes one slot survivable.** With a single slot the derived RAM
  budget grows large enough that the engine maps the **10.7 GiB PLE table into host RAM**; on a
  15.6 GiB / 0-swap host the kernel kills it before it reports ready. The reserve keeps the table on
  the drive and the host alive.

The trade-off, now backed by a real trace rather than reasoning: **exactly one resident KV/GDN
session.** A second long conversation re-prefills instead of resuming, costing **19–60 s** on the
23k–71k turns in [§9.16](benchmarks/results.md) and **45.6–125.4 s** on the 54k–141k turns in
[§9.18](benchmarks/results.md), against `0.89 s` when the session resumes. For many concurrent long
sessions, queue requests rather than adding slots.

### Why 256 QAT experts, not pruning and not 1-bit

* The served `Compact.strata` carries **256 experts** trained with QAT. Its `llama.cpp` sibling GGUF is
  `14.47 GiB` at `IQ3_XXS` on the expert tensors — roughly **`~3.4` bits per weight**, a near-lossless
  placement at **`6.18 ± 0.18` WikiText-2 PPL**.
* **Pruning is not the shortcut it looks like.** A REAP-128 build — half the experts, **`4.37` bpw**,
  *more* bits per weight than the shipped model — measures **`13.66 ± 0.47` PPL, `2.21×` worse**, and
  coding collapses from `5/6` to **`3/6`** at 128k and **`2/6`** at 256k. Recall and tool calling held
  at `2/2` and `4/4` — which is why a speed-or-tools-only benchmark would have shipped the pruned model.
* **Disclosure:** those PPL rows compare two GGUF files, not the served `Compact.strata` bytes. Valid
  for "pruning costs capacity that bits do not buy back"; not a perplexity of the deployed artifact,
  which is graded **`16/18`** on the objective battery.

### Why `FAST` (`STRATA_NV_Q4=1`) and not `EXACT`

On `sm_86`, `STRATA_NV_Q4_EXACT=1` turns off **both** optimisations the decoder depends on: `win_tc_on`
(the `m16n8k32` Tensor Cores the DFlash2 verify pass runs on) and `lru_on` (the VRAM LRU that keeps
host-resident experts hot). That is **`104.6 → 66.2 tok/s` at 2k (`−37 %`)**, acceptance
`0.65 → 0.5125`, placement `90.1 % → 95.7 %`. It does not even buy quality: **`6/8` in EXACT against
`7/8` in FAST**. `FAST` is shipped.

### Why Wave 8.1 — and what was dropped

Wave 8 asked whether a drafter can help at `temp > 0`, where a greedy-clone drafter stops predicting
the sampler's own draws. Wave 8.1 says yes, exactly: proposals come from a selector-scored top-16 `q`
and are accepted with `min(1, p/q)`, so the emitted text still follows `p`.

* **Lossless `PQ_SEL` + suffix index at `ctx ≥ 6` is the win: `118.8 → 144.6 tok/s`, `+21.7 %`** on the
  whole-file rewrite, with zero distribution bias — exact-law TV distance `9.8e-17 – 1.3e-16` across six
  sampling configurations, not a Monte Carlo approximation.
* **`--chunk 512` trades placement for prefill.** Prefill gains `+14–21 %`; the extra activation
  workspace comes out of the expert pool, so placement drops **`95.7 % → 85.9 %`**. That is the one
  number that moved the wrong way.
* **Native `hold=N:ID` + `RESUME` removes a whole re-prefill**: `14,035.8 ms → 112.0 ms` at 16K on the
  engine protocol, `15.3 s → 1.4 s` live.
* **The acceptance percentage was a denominator bug.** Strata divided by `rounds × (N_max − 1)`,
  inflating it 3–4× and printing `16–26 %` on `temp 1.0` traffic; against what was actually offered,
  the same traffic is `90.3–94.1 %` on the code probe and `67.2 → 73.5 %` on the agent probe.
* **Dropped on evidence:** `MTP` (`drafts_offered: 0`, its `2,159 MiB` reserve cost 21 points of
  placement and 8–18 tok/s), `--ple-cache-mib` (disabled above 512 MiB; where it allocates, `c=4`
  decode drops `~40 %`), `conversation_cache` / `--suffix-draft` (discarded by the launcher),
  `--spec-draft-n-max 2` (faster greedy, worse sampled) and static `-ot` offload.

### Vision floor, and the honest comparison against 128 GiB of unified memory

* **The reserve was a floor, not a guarantee — and it is gone.** At wave 6's `380` the picture forward
  dies inside `gdn_run(conv)` at 262144; `640` passes with only `187 MiB` left, so wave 8.1 shipped
  `768` — `315–337 MiB` free, GPU encode in `1.70 s` — and after a 17.5k `RESUME` even that fell back to
  the **CPU encoder** (`cudaMalloc … out of memory`), still answering `Red / Blue / 3060` in `5.3 s`.
  Wave 8.3 replaces the floor with `--vision-ondemand`: `1,082 MiB` of addresses, `0 MiB` of card, `872
  MiB` borrowed per picture and all `436` chunks returned, so the same call after a `17.7k` prompt runs
  on the GPU in `3.165 s` with `171 MiB` free ([§9.18](benchmarks/results.md)).
* **Against a 128 GiB Strix Halo APU it is `16/18` vs `18/18`.** This card is `1.6–2.0×` faster on
  single-stream prose (`106.3` vs `52.3` at 2k) on `12.4 GB` of VRAM; the 128 GiB box keeps prefill
  (`1,960` vs `1,042 tok/s`) and 1,024-token code edits (`122.2` vs `66.8`) on a `96.4 %` acceptance
  drafter, and solves the two tasks this one misses ([§9.14](benchmarks/results.md)).

## Quickstart: reproduce Wave 8.3

**Step 1 — hardware floor.** GPU: **12 GB NVIDIA, `sm_86`+** (RTX 3060 12 GB, GA106) — holds KV + expert
pool + vision reserve at 262,144, and `FAST` exists because `win_tc` (`m16n8k32`) is available there.
RAM: **16 GB, 0 swap** (15.6 GiB DDR5) — the PLE table must stay on disk. Disk: **~30 GB local
NVMe/SSD** — the PLE is faulted in fine-grained random reads, **never NFS**.

**Step 2 — model and drafter files.** Exact paths from
[`config/strata-compact-256k-dflash2.json`](config/strata-compact-256k-dflash2.json); these files are
not distributed in this repo:

```
/models-cache/qwen4-strata/
├── Qwen4-35B-A3B-Compact.strata                  the 256 QAT-expert serving artifact
├── Qwen4-35B-A3B-PLE-Q4.gguf                     10.7 GiB engram-IQ4_NL PLE table (--ple-gguf)
├── Qwen4-35B-A3B-Vision.strata                   vision bundle (--vision)
└── data/packs/qwen4-35b-a3b-compact/tokenizer    tokenizer dir
/models-cache/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack    DFlash2 drafter (q4_0-selq4)
```

The 1M fallback additionally needs the `llama.cpp` lineage —
`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf` (14.47 GiB) and
`engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`; flags in
[`docs/legacy-llamacpp.md`](docs/legacy-llamacpp.md).

**Step 3 — build, and prove the sampler and the KV mapping.**

```bash
git clone <Niko1221/Strata checkout> && cd Strata && git checkout 7db50583
git apply /path/to/patches/strata-wave83.patch      # 14 files, +1773/−152, applies clean
cmake -B build -DQ4LITE_CUDA_ARCH=86 -DQ4LITE_BW_Q4=ON && cmake --build build -j
strata-q4-lite --version        # 0.1.78: vision=1 mtp=1 loop=1 parallel=1 serve=1 dflash2=1

# the exactness proof and the elastic-KV invariant: no engine, no GPU
g++ -O2 -std=c++20 tests/test_sampled_spec_pq.cpp -o /tmp/pq && /tmp/pq     # 113 checks, 0 failed

# the vision lease arithmetic: build it inside the engine tree, still no card
g++ -O2 -std=c++20 -Iengine/src/ling32 -Iengine/src/q4lite -Iengine/include \
    /path/to/tests/test_vision_ondemand.cpp -o /tmp/vo && /tmp/vo           # 421 checks, 0 failed
```

**Step 4 — launch with the shipped config.** Start `llama-swap` with
[`config/llama-swap.yaml`](config/llama-swap.yaml) (it launches the Strata control, which reads
[`config/strata-compact-256k-dflash2.json`](config/strata-compact-256k-dflash2.json)), then set the
thirteen env entries from that file. Two are not optional: **`STRATA_INSTALL_DIR=/tmp/strata-install`**
(the control resolves its data folder through the install root; if that root is read-only the DFlash2
planner dies in `tuned_path(None)`), and **`LD_LIBRARY_PATH=<strata build dir>:<cuda-12 runtime dir>`**
(the engine links `libcudart.so.12`, which stock CUDA-13 images do not ship; without it the control
starts the engine **without the picture reader** and vision disappears silently instead of failing).

The seven A/B tuning switches — `STRATA_NV_Q4=1`, `STRATA_BW_Q4_SAMPLED_SUFFIX=1`,
`STRATA_BW_Q4_SAMPLED_SUFFIX_MIN_CTX=6`, `STRATA_BW_Q4_SAMPLED_PQ=1`, `STRATA_BW_Q4_SAMPLED_PQ_SEL=1`,
`STRATA_BW_Q4_DF2_CHAIN=0`, `STRATA_Q4_SPEC_GPU=0` — plus wave 8.3's `STRATA_VISION_ONDEMAND=1`, which
is what turns the `--vision-reserve-mib 0` in the run config into a real lease
([§9.18](benchmarks/results.md)). The run config keeps `"reasoning_loop_recovery": false` — why
`"stop"` was tried and reverted is in [§9.16](benchmarks/results.md). Then:

```bash
curl -s http://127.0.0.1:11434/v1/models | jq -r '.data[].id'   # qwen4-gsq-256k  qwen4-gsq-1m
```

Agents should send **`max_completion_tokens: 32768`** and bound cost with the prompt: a tight
`max_tokens` does not just truncate, it fires the thinking wrap-up and doubles prefill on long prompts
(`36 s → 54 s` at 16k, [§9.13](benchmarks/results.md)). Keep prompts **structured** — "add flag X, run
`--help`, keep the flags" is what makes the real Pi suites in [§9.16](benchmarks/results.md) clean;
open-ended prompts are what makes Suite A loop.

**Step 5 — verify with the bundled harnesses.** Every number here re-derives against your endpoint:

```bash
python3 benchmarks/wave7_shootout.py --name mine --base-url http://127.0.0.1:11434 \
    --model qwen4-gsq-256k --max-ctx 262144 --metrics-url http://127.0.0.1:11434/upstream/qwen4-gsq-256k/metrics
python3 benchmarks/quality_battery.py --base-url http://127.0.0.1:11434 --model qwen4-gsq-256k
python3 benchmarks/vision_gate.py --base-url http://127.0.0.1:11434 --model qwen4-gsq-256k
python3 benchmarks/wave7_shootout.py --self-check && python3 benchmarks/quality_battery.py --self-check
```

## Repository layout

| Path | What it is |
|---|---|
| [`benchmarks/results.md`](benchmarks/results.md) | the immutable experiment log, §1–§9.18: every table, rejected arm, shootout and OOM case |
| [`benchmarks/wave7_shootout.py`](benchmarks/wave7_shootout.py) | speed ladder, needle recall, coding `pass@1`, tool-calling contract; `--self-check` |
| [`benchmarks/quality_battery.py`](benchmarks/quality_battery.py) | the eight graded tasks, graded by execution not by reading prose; `--self-check` |
| [`benchmarks/vision_gate.py`](benchmarks/vision_gate.py) | the real picture gate; generates its own PNG |
| [`config/llama-swap.yaml`](config/llama-swap.yaml) | the live gateway config: both profiles, env, rollback notes |
| [`config/strata-compact-256k-dflash2.json`](config/strata-compact-256k-dflash2.json) | the tuned Strata run config: `--max-ctx 262144`, `--kv q4_0`, reserves, DFlash2 pack, `reasoning_loop_recovery: false` |
| [`patches/strata-wave83.patch`](patches/strata-wave83.patch) | the deployed engine patch, `14 files, +1773/−152`, `sha256 542af4ac…`, applies to `7db50583` — `--vision-ondemand`: a VMM lease from the elastic tier's `ChunkPool` instead of a fixed vision reserve |
| [`patches/strata-wave81.patch`](patches/strata-wave81.patch) | the previous wave, `8 files, +714/−124`, `sha256 7a4e6d87…`, applies to `7db50583` — includes the upstream elastic KV fix, still what the `strata-wave81` rollback build ships |
| [`tests/test_sampled_spec_pq.cpp`](tests/test_sampled_spec_pq.cpp) | the exactness + edge-case + elastic-KV harness, `113` checks, plain `g++`, no GPU |
| [`tests/test_vision_ondemand.cpp`](tests/test_vision_ondemand.cpp) | the lease harness: byte arithmetic, borrow/release, a tier that cannot pay, a driver that cannot map, exception unwind, `421` checks, no GPU |
| [`docs/legacy-llamacpp.md`](docs/legacy-llamacpp.md) | the older `llama.cpp` 256k/512k/1M recipes, fork-only flags, and the **VRAM sizing formula**; home of the `qwen4-gsq-1m` fallback |
| [`LICENSE`](LICENSE) | MIT |

## Reading the numbers honestly

* Decode is `(completion_tokens − 1) / (end − ttft)` on client deltas, engine-timed where stated;
  medians of `n ≥ 4` samples per arm after one discarded warm-up. **Output end-to-end is
  `out / wall_s`** — prompt tokens are never counted as output. Prefill is the engine's own `pp`.
* Quote the rung and the temperature with every figure. `104.6` is **greedy** at a **1.9k** prompt;
  `57.41` is the same profile at **234.8k**; `145.4` is a sampled **whole-file rewrite**;
  `63.8–125.7` (median `86.6`) is a real agent session across 25.4K–141K of context, and `60.7–85.7`
  was the same workload on Wave 8.2. Per-stream rates from a 2-stream run **do not add** — one
  resident slot serves them in turn, so `~87 tok/s` is the wall-clock bound.
* The context ladder's prompts are synthetic archive text — right for prefill/decode versus context
  length, useless for judging prose. Prose judgement rests on the graded harnesses and the real Pi
  suites in [§9.16](benchmarks/results.md). The `§9.14` prose rows are length-sensitive on both
  machines, so they compare drafting setups as much as machines; the disclosures — PPL caveat, `c2`
  arithmetic — are in [§9.12](benchmarks/results.md) and [§9.15](benchmarks/results.md).

MIT — see [LICENSE](LICENSE).
