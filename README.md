# Qwen4-35B-A3B on a single RTX 3060 12 GB — 256k / 512k / 1M context recipes

Hand-tuned `llama.cpp` inference recipes for **Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS** on a consumer
12 GB GPU. Three context profiles, all validated end to end, all served through `llama-swap`:

| | 256k | 512k | 1M |
|---|---|---|---|
| decode (greedy) | **84.9 tok/s** | **67.0 tok/s** | **39.9 tok/s** |
| decode (`temp 1.0`) | **68.7 tok/s** | **56.2 tok/s** | **35.1 tok/s** |
| vs. original 1M baseline | **+181 %** | **+122 %** | **+32 %** |

The interesting part is not the peak number, it is *where the VRAM goes*. On a 12 GB card the
choice is never "more context or more speed" — it is whether the last few hundred MiB become a
dynamic MoE expert cache, a bigger batch, or another 256k of KV cache. Each of the three profiles
spends that budget differently, and the numbers above are what each choice was worth.

---

## Deployed MVP (verified 2026-12-12, wave 8.1 arm A3)

The three profiles above are the tuning record. What is actually deployed today is **two profiles**,
because a single-slot **256k** serving profile with speculative decoding replaced both 256k and 512k.
The resident profile is served as **`qwen4-gsq-256k`**; the older `qwen4-gsq-128k` name stays in the
config as a compatibility alias for the same upstream.

Wave 8.1 (arm A3) is what runs on the card today: the same engine lineage, now with **lossless
sampled speculative decoding** (suffix-index proposals accepted by the exact `min(1, p/q)` rule, so
`temp > 0` output still follows the target distribution), `--chunk 512` prefill, a native engine
`hold=N:ID` + `RESUME` thinking budget, and acceptance telemetry measured against a real denominator.
The two artifacts that make it reproducible are tracked in this repo:
[`patches/strata-wave81.patch`](patches/strata-wave81.patch) (7 files, +703/−122, applies clean to
`7db50583`) and [`tests/test_sampled_spec_pq.cpp`](tests/test_sampled_spec_pq.cpp) (**105 checks, 0
failed**, builds with `g++ -O2 -std=c++20`, no GPU). Full numbers, the `A0`–`A3` matrix and the
methodological caveats: [`benchmarks/results.md` §9.15](benchmarks/results.md#915).

| | `qwen4-gsq-256k` | `qwen4-gsq-1m` |
|---|---|---|
| Engine | engine `strata-q4-lite` **0.1.78**, **wave-8.1 build** (`7db50583` + [`patches/strata-wave81.patch`](patches/strata-wave81.patch)), DFlash2 on, `--chunk 512` | llama.cpp fork `llama-cpp-wave7-sm86-znver4` (build 13212, `a60d83242`) |
| Context | **262144**, 1 slot (`--parallel 1`) | 1048576, 1 slot |
| Resident | yes — `ttl: 0`, preloaded at startup, re-armed by `skynet-keepalive.timer` | no — `ttl: 300` |
| Experts in VRAM | **85.9 %** of the expert bytes (8794 MiB on the card, 1446 MiB in pinned host memory; 219 of 255 ranks) — wave 7 reached **95.7 %** (7884 of 8189), so `--chunk 512` spends placement on prefill | not placed by Strata |
| Speculative decoding | **DFlash2**, `q4_0-selq4` pack, `--spec 6 --draft-conf 0.60`, plus the **suffix index + exact-PQ sampled path** (90–94 % real acceptance at `temp 1.0`) | none |
| Decode | **144.6 tok/s** sampled 4k code edit (`temp 1.0`, was 118.8), **104.6** greedy @ 2k, **76.3** @ 117k, **57.4** @ 235k | ~6–13 tok/s |
| Prefill | **1,221–1,298 tok/s** on the 2k/4k rungs (was 1,068.9) | ~31 tok/s warm |
| KV cache | **`q4_0`**, 1.74 GiB at 262144 tokens | `q4_0`, ~9448 MiB at 1M |
| VRAM free under load | **295–319 MiB** (NVML minimum, including a real vision call) | ~65–99 MiB |
| Vision | **real multimodal** — 400×200 PNG read back as `Red / Blue / 3060` | `mmproj`, `--no-mmproj-offload` (host side) |

* **Wave 8.1 A3 raises the sampled path by 21.7 % and costs nothing measured.** `A0`–`A3` on the same
  binary, `llama-swap` stopped, six probes: `A3` (suffix index at `ctx ≥ 6` + selector-scored top-16
  PQ) takes the 4k code refactor at `temp 1.0` from **118.8 → 144.6 ± 8.9 tok/s**, and it is the best
  arm on the two agent probes (**70.2** at `t0.6`, **66.4** at 16k `t1.0`) where suffix-only regresses
  flow text. Probe-mean **88.8 → 93.5**, zero regressions: the one cell below control is `s2` at
  −2.0 %, on a draft stream that is bit-identical (`930/833`) in all four arms because the switches
  live in `decode_sampled` only. Live through the gateway the same probe lands **130.3–144.2 tok/s**.
* **`--chunk 512` is not free, and the honest number is placement.** The live process reports
  **8794 MiB** of expert bytes on the card against **1446 MiB** pinned in host memory (219 of 255
  ranks) — **85.9 %**, where wave 7 sat at 95.7 % (7884 of 8189). The extra activation workspace a
  512-token chunk needs comes out of the expert pool; the prefill gain above is what it buys. Card
  headroom under load is the correspondingly tighter **217 MiB** at idle with a code context resident.
* **A wrap-up no longer re-reads the prompt.** The thinking budget is an engine-level
  `hold=N:ID` + `RESUME` now, not a server-side second pass: on the engine's own protocol a 16k
  wrap-up costs **112.0 ms** against **14,035.8 ms** (32 prefill chunks → 1, 16,447 tokens reused,
  **≈12.3 s saved**), and live through `llama-swap` a 17.8k follow-up goes **15.3 s → 1.4 s**
  (`RESUME 17658`, **≈13.9 s saved**) with coherent continuation.
* **The accept percentage is finally honest, and that matters more than it sounds.** Strata's stock
  counter divided by `rounds × (N_max − 1)`, which inflated the denominator 3–4× and made `temp 1.0`
  traffic read as **16–26 %** acceptance. Measured against what was actually offered, the same traffic
  is **90.3–94.1 %** on the code probe and **67.2 → 73.5 %** on the 1.0-sampling agent probe. Any
  acceptance number from a pre-8.1 build is not comparable.
* **256k fits on the 3060 in a single slot, at 104.6 tok/s.** Wave 6 could not use one slot: with a
  single slot the engine stopped declining and mapped the 10.7 GiB PLE table into host RAM, and a
  15.6 GiB / 0-swap host was OOM-killed before it reported ready. `--ram-reserve-mib 8192` keeps the
  table on the drive (`PLE table: stays on the drive`), which unlocks `--parallel 1` — the
  precondition for DFlash2 — and turns one slot's mixers arena into expert weights.
* **FAST (not EXACT) is the shipped mode, and it is worth +58 %.** `STRATA_NV_Q4=1` stays;
  `STRATA_NV_Q4_EXACT=1` is off. On sm_86 the exact path disables **both** `win_tc_on` — the
  m16n8k32 Tensor Cores the DFlash2 verify pass runs on — and `lru_on`, the VRAM LRU that keeps the
  ~4 % host experts hot. That is 66.2 tok/s at 2k in EXACT against **104.6** measured in FAST, and
  it costs expert placement too (90.1 % vs **95.7 %** on the card, both measured at wave 7's chunk
  size — wave 8.1's `--chunk 512` then moves FAST itself to 85.9 %, see below). Quality does not
  suffer: the objective battery scores **7/8 in FAST against 6/8 in EXACT**.
* **`104.6 tok/s` is a `temp 0.0` number — read the sampling rows before quoting it.** Greedy decode
  on a 2k prompt measures **104.6–106.3 tok/s**, and that is the honest figure for a benchmark, not
  for a chat. Turn the sampler on and the same card gives **93.7 tok/s** at `temp 1.0` on the same 2k
  prompt, **76.2** on a 1k-token prose reply over 16k of context, and **57–69 tok/s** whenever the
  model thinks first — 69.1 tok/s on a real 1,360-token agent turn at 26.1 % draft acceptance
  (measured in §9.13). Reasoning is not free, and a tight `max_tokens` can cost you a whole second
  prefill: see §9.13 for the forced-`</think>` double-pass finding and use
  `max_completion_tokens: 32768`. Quote the rung and the temperature with the number: the `104.6` is
  greedy decode at a **1.9k-token** prompt with the full **262,144** window allocated, and the same
  profile at **234.8k** input decodes **57.4 tok/s** behind a **250 s** TTFT (§9.15).
* **Against a 128 GiB unified-memory Strix Halo it is 16/18 vs 18/18.** Head-to-head with
  `bosgame/qwen38-halogen` on identical harnesses: this card wins single-stream prose by **1.6–2.0×**
  (106.3 vs 52.3 at 2k, 86.0 vs 51.8 at 16k) on **12.4 GB of VRAM against 47.3 GB of RAM**, while the
  128 GiB box keeps prefill (**1,960 vs 1,042 tok/s**), 1,024-token code edits (**122.2 vs 66.8**) and
  a perfect quality score. Full table and verdict in
  [`benchmarks/results.md` §9.14](benchmarks/results.md).
* **`--vision-reserve-mib 768` is the 256k vision floor.** The wave-6 value of 380 MiB OOMs the card
  inside `gdn_run(conv)` at 262144; 640 passes with only 187 MiB left, so 768 is what survives a
  picture plus a long prompt.
* **The quality scorecard is objective, not impressionistic.** `7/8` hard battery (combinatorics
  miss, the other seven executed and compared), `5/6` coding `pass@1` (`glob_matcher` matched
  `*.py` against `main.pyc`; the other five pass their hidden tests), `4/4` on the S2 tool-calling
  contract (non-stream calls, streamed delta reassembly, `tool` role round-trip, `json_schema`),
  **needle PASS at 100k and at 200k**, and the **real vision** gate above. `0 Xid`, `0 OOM` across
  the whole wave.
* **Pruning the experts is not a shortcut.** A REAP-128 build — 50 % of the experts, **4.37 bpw**,
  i.e. *more* bits per weight than the shipped IQ3_XXS — measures **13.66 ± 0.47 WikiText-2 PPL
  against 6.18 ± 0.18**, a factor of **2.21×**, and coding collapses to 3/6 at 128k and 2/6 at 256k.
  The bits freed by pruning do not buy back the capacity: 256 QAT experts win even at true 4-bit.
* **Three environment fixes are load-bearing.** `STRATA_INSTALL_DIR=/tmp/strata-install` (the control
  plane resolves its data folder through the install root, and `/opt/llama` is read-only, so without
  it the DFlash2 planner dies in `tuned_path(None)`); `LD_LIBRARY_PATH=/opt/llama/strata-wave81:
  /opt/llama/strata-v0.2.29-kvfix` (the wave-8.1 engine links `libcudart.so.12`, which the image does
  not ship, and the engine's own `--features`/`--info` probes need it or it starts *without the
  picture reader*); and `HOME=/tmp`.
* **MTP is off, deliberately.** `--mtp` loads the drafter but `drafts_offered` stayed **0** at
  temperature 0.7 and at 0; its 2159 MiB reserve cost 21 points of experts and 8–18 tok/s of decode.
  DFlash2 is the drafting path that pays here.
* **`qwen4-gsq-1m` moved builds.** `llama-cpp-wave7-sm86-znver4` (13212, `a60d83242`, carrying
  upstream `#34075 + #33695 + #33976`) is the first build where `LLAMA_QWEN4_PLE_CACHE=1` has the
  code behind it, and it links the CUDA 12 runtime like everything else here.
* **`skynet-keepalive.timer`** (user unit, every 5 min) reads `/running` and, only when nothing is
  loaded — e.g. after a 1M request expired on `ttl: 300` — sends a 1-token request to reload 256k.
* **1M is the long-context fallback.** Still the llama.cpp fork, `-ub 16 --no-op-offload
  --moe-cache-mib 448` — the 1M KV cache is ~9448 MiB, so there is nothing left to trade.
* **`--ple-cache-mib` is not used.** Above 512 MiB the fork refuses to allocate the cache and
  silently disables it; where it does allocate (128/512 MiB) concurrency-4 decode drops ~40 %.
  Details and the numbers in
  [`benchmarks/results.md` §9.4](benchmarks/results.md).
* **The PLE table is the `engram-IQ4_NL` variant** (10.7 GiB), not the 38.15 GiB BF16 n-gram table
  the older sections below were measured with. It is 3.6× smaller on disk and 32 % faster on
  single-stream decode.
* **Metrics have to survive a swap.** The engine's own `/metrics` vanish whenever `llama-swap`
  unloads the profile, so the scrape target is
  `/upstream/qwen4-gsq-256k/metrics/prometheus` on the gateway (`skynet:9800`): it proxies to
  whichever upstream currently serves that model and returns the `llamacpp:*` counters. The NVML
  numbers come from `/usr/bin/nvidia-smi`, replaced by a small ELF shim linked against
  `libnvidia-ml.so.1` because the packaged stub returned nothing for `--query-gpu=memory.free`.

Both profiles are served by one `llama-swap` on `:11434`; the exact live configuration is
[`config/llama-swap.yaml`](config/llama-swap.yaml), and the tuned Strata run config it points at is
mirrored as [`config/strata-compact-256k-dflash2.json`](config/strata-compact-256k-dflash2.json).
Every number above is reproducible with the harnesses in this repo:
[`benchmarks/wave7_shootout.py`](benchmarks/wave7_shootout.py) (speed ladder, needle, coding
`pass@1`, tool contract), [`benchmarks/quality_battery.py`](benchmarks/quality_battery.py) (the
eight graded tasks) and [`benchmarks/vision_gate.py`](benchmarks/vision_gate.py) (the real picture
gate — it draws the 400×200 card in memory, so there is no binary blob to trust). Full tables:
[`benchmarks/results.md` §9](benchmarks/results.md), with the 99 % tuning and the real 1M test in
[§9.10](benchmarks/results.md), the wave-6 multi-session comparison in [§9.11](benchmarks/results.md),
the wave-7 cutover, scorecard and REAP-128 PPL result in [§9.12](benchmarks/results.md), the
temperature × reasoning-effort matrix in [§9.13](benchmarks/results.md), the 128 GiB Strix Halo
head-to-head in [§9.14](benchmarks/results.md), and the wave-8.1 A3 cutover — the `A0`–`A3` matrix,
`--chunk 512`, `hold`/`RESUME` and the honest acceptance telemetry — in
[§9.15](benchmarks/results.md#915).

---

**Running this on your own card?** Read [Prerequisites and required files](#prerequisites-and-required-files),
then [Step-by-step setup](#step-by-step-setup-guide), then size your own profiles with
[Adapting to your own hardware](#adapting-to-your-own-hardware-sizing-formula). Everything measured
below stays here as the reference point; the tunable part is expressed as a formula over VRAM,
context and thread count, so an 8 GB, 16 GB or 24 GB card lands on its own numbers.

---

## Hardware and environment

| Component | Detail |
|---|---|
| GPU | 1 × NVIDIA GeForce RTX 3060, 12 GB, **sm_86** (GA106, 360 GB/s peak HBM-class bandwidth) |
| CPU | **8 vCPU KVM guest** on an AMD Ryzen 5 7500F (Zen 4, AVX-512), 7 threads used for inference |
| RAM | **15 GB DDR5**, **57.9 GB/s** measured sequential read |
| Model | **Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS** (internal tag `qwen4exp`), MoE, 3B active |
| Main GGUF | 14.47 GiB, `IQ3_XXS` for the expert tensors (984 scattered `IQ2/IQ3` GEMVs per token) |
| PLE table | **10.7 GiB `engram-IQ4_NL`** per-layer-embedding table, `--ple`, mapped from disk (the earlier measurements used the 38.15 GiB BF16 n-gram table) |
| Vision | BF16 `mmproj`, `--no-mmproj-offload` (host side) |
| KV cache | **`q4_0` for both K and V** (`-ctk q4_0 -ctv q4_0`), 8.9 KiB/token |
| Runtime | custom `llama.cpp` build `88a9a4c`, tag `sm86-znver4` (CUDA sm_86, AVX-512 Zen 4), `mmap` + lazy mmap on |
| Orchestration | `llama-swap` with capacity routing across the three profiles |

The 38 GiB PLE table lives on the host and is *not* resident: it is `mmap`ed and faulted per
n-gram lookup, which is why host RAM pressure matters as much as VRAM pressure here. The 8-VM-CPU
budget is the hard ceiling on expert `GEMV` throughput and is what the whole exercise is about.

Everything below is measured, not estimated, on the machine described above. Raw tables:
[`benchmarks/results.md`](benchmarks/results.md). Ready-to-run config: [`config/llama-swap.yaml`](config/llama-swap.yaml).

---

## Prerequisites and required files

Nothing here is specific to a 12 GB card except the numbers. The third section turns the numbers
into yours.

### Hardware minimums

| Resource | Minimum | What we ran | Why it matters |
|---|---|---|---|
| GPU | 8 GB NVIDIA, `sm_70` or newer | 12 GB RTX 3060, `sm_86` | holds the KV cache, the MoE expert cache and the dense weights at once |
| CPU | 8 threads with AVX2 | 8 vCPU Zen 4, AVX-512 | the ~984 host-resident expert `GEMV`s per token are issued here; this is the hard ceiling |
| RAM | 16 GB | 15 GB DDR5 | the PLE table is `mmap`ed and faulted from disk every token (10.7 GiB deployed, 38.15 GiB for the BF16 variant) |
| Disk | ~60 GB free on SSD | NVMe | the PLE is read in fine-grained random faults, not sequentially |

Disk arithmetic: main GGUF 14.47 GiB + PLE **10.7 GiB** (`engram-IQ4_NL`; the BF16 n-gram variant is
38.15 GiB) + an optional BF16 `mmproj` of a few GiB → plan on ~30 GB free with the engram table,
~60 GB with the BF16 one. Keep it on the **local SSD** (`/models-cache` in the shipped config),
never on a network mount. A SATA SSD works but the PLE page faults become visible in TTFT; spinning
rust makes the model effectively unusable.

RAM is the resource people underestimate. 16 GB is the floor — as the first tokens fault 38 GiB of
PLE table through the page cache, a small-RAM host spends its time evicting instead of decoding.
24–32 GB removes that pressure entirely and is the single cheapest upgrade after the GPU.

### A `llama.cpp` build with the `qwen4exp` fork extensions

Stock upstream `llama.cpp` will not run these recipes. Verify your build before you debug anything
else:

```bash
llama-server --help | grep -E -- '--ple|--lzm|--moe-cache-mib|--moe-cache-cpu-share|--op-offload|--no-mmproj-offload|--spec-type|-ctkd|--n-cpu-moe'
```

Every flag in the recipes has to appear in that output. A missing `--ple`, `--lzm`,
`--moe-cache-mib` or `--op-offload` means that binary cannot reproduce the profiles at all — no
amount of tuning substitutes for the fork. These are the fork-side extensions the recipes depend
on:

| Flag | Purpose |
|---|---|
| `--ple <file>` | load the n-gram / per-layer-embedding table (10.7 GiB `engram-IQ4_NL`, or the 38.15 GiB BF16 shard) |
| `-lzm on` / `-lm mmap` | lazy `mmap` load mode; without it the PLE is not paged on demand |
| `--moe-cache-mib N` | dynamic LRU MoE expert cache in VRAM — the core optimisation of this repo |
| `--moe-cache-cpu-share F` | split that cache between VRAM and host RAM (measured worse, see below) |
| `--op-offload` / `--no-op-offload` | run host-resident expert GEMMs on the GPU for prefill |
| `--spec-type draft-mtp` + `-ctkd/-ctvd` | MTP speculative decoding using the model's own draft head |
| `--no-mmproj-offload` | keep the vision projector on the host side |

Everything else in the command lines (`-m`, `-c`, `-ngl`, `--n-cpu-moe`, `-ot`, `-fa`, `-b`, `-ub`,
`-t`, `-ctk/-ctv`, `--jinja`, `-np`, `--cache-ram`, `--metrics`, `--alias`) is standard
`llama-server`; if one of those is missing too, you have an older snapshot than the one measured
here. Build with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<your sm, e.g. 86>`, and set the CPU
architecture flags to your actual ISA (`-DGGML_NATIVE=ON` or an explicit `-march=`) — the measured
build is Zen 4 / AVX-512, and the expert `GEMV` path is hand-vectorised, so this is not cosmetic.

### The model files

All three live in one directory, `/models-cache/qwen4-gsq-rco/` in the shipped config:

```
/models-cache/qwen4-gsq-rco/
├── Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf   14.47 GiB total — required
├── Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf   shard 2 of the same model — required
├── engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file        10.7 GiB PLE table, `--ple` — deployed
├── ngram/Qwen4-35B-A3B-ngram-BF16.gguf                 38.15 GiB PLE table, `--ple` — alternative
└── mmproj-Qwen4-35B-A3B-BF16.gguf                      vision projector — optional
```

`/models-cache` is the **local SSD**, not a network mount: the PLE table is faulted in fine-grained
random accesses during decode, and serving it over NFS turns every lookup into a network round trip.
On the reference host it is `/home/<user>/models-cache` on `/dev/sda1`, bind-mounted into the
container as `/models-cache`. A separate NFS mount (`/models`) is kept for bulk storage only and is
deliberately not referenced by any command here.

Two PLE variants exist and only one is needed: the deployed **`engram-IQ4_NL`** (10.7 GiB) and the
older BF16 n-gram table (38.15 GiB). The engram variant is what the 2026-12-09 measurements used —
see [`benchmarks/results.md` §9.3](benchmarks/results.md) for why it is both smaller and faster.
Numbers in sections 1–7 below were measured against the 38.15 GiB BF16 table.

* **Main model** — `-m` points at shard 1; if your copy is a single `.gguf`, point `-m` at that
  instead. `IQ3_XXS` for the expert tensors is what keeps 35B useful on 8–24 GB.
* **PLE / n-gram table** — the file behind `--ple`. It is not optional: the model's per-layer
  embeddings live in it, and the model will not produce coherent output without it. Keep it on the
  fastest disk you have.
* **`mmproj` (vision)** — **optional.** If you do not need image input, delete `--mmproj <file>` and
  `--no-mmproj-offload` from every command and from the `llama-swap` config. You save the
  projector's host-side RAM copy and a little load time; throughput, VRAM budget and context are
  unaffected.

### Orchestration: `llama-swap` or plain `llama-server`

Both work. `llama-swap` is what the deployed setup uses so a single OpenAI-compatible endpoint can
serve `qwen4-gsq-256k` (1 slot) and `qwen4-gsq-1m` by model name, loading and evicting profiles on
demand; the three-context layout in the tables below (256k / 512k / 1M) is served by the same
mechanism with the older profile set. It is **not** required: each profile below is a complete
standalone `llama-server` command you can run directly.
Drop `llama-swap` if you only ever want one context size.

---

## Step-by-step setup guide

Five steps, ~20 minutes plus download time. Paths are placeholders — set them once in your
shell.

### Step 1 — Place the GGUF shards

```bash
QT=/models-cache/qwen4-gsq-rco          # <- your directory
ls -lh "$QT"
# expect: main shard(s) ~14.47 GiB total, engram/…-IQ4_NL.gguf_file 10.7 GiB, optional mmproj
```

Export the paths you will reuse everywhere:

```bash
BIN=/opt/llama/llama-cpp-qwen4-opt-sm86-znver4/llama-server         # <- your fork build
M="$QT/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE="$QT/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"      # deployed; ngram/…-BF16.gguf also works
MMPROJ="$QT/mmproj-Qwen4-35B-A3B-BF16.gguf"                 # omit if you skip vision

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
```

### Step 2 — Verify the fork flags

```bash
"$BIN" --help | grep -cE -- '--ple|--lzm|--moe-cache-mib|--op-offload|--spec-type'
# 5+ matching lines means the build has the extensions; 0 means it is stock llama.cpp
```

Do not skip this. Every failure mode that looks like "the recipe does not work" starts with a
binary that silently ignored `--moe-cache-mib` or `--ple`.

### Step 3a — Run standalone

Use the matching command from
[Ready-to-run standalone commands](#ready-to-run-standalone-commands), replacing `$BIN`, `$M`,
`$PLE` and `$MMPROJ` with your paths, and the `--moe-cache-mib` value with the one your card's row
gives in the [sizing table](#starting-points-by-vram). If you skipped vision, delete
`--mmproj "$MMPROJ" --no-mmproj-offload`.

### Step 3b — Or hand it to `llama-swap`

```bash
cp config/llama-swap.yaml ./llama-swap.local.yaml
$EDITOR ./llama-swap.local.yaml     # binary path, model paths, LD_LIBRARY_PATH, capacities
llama-swap --config ./llama-swap.local.yaml --listen 127.0.0.1:8080
```

In the config, three fields are yours to change: the `cmd` paths, the
`LD_LIBRARY_PATH` under `env`, and `routing.router.settings.capacity.pools.gpu0`, which is your
VRAM total in MiB minus ~90. The per-model `capacities.gpu0` values only need to be small enough
that two profiles never co-reside; with one card and `ttl: 0` they rarely matter.

### Step 4 — Verify and smoke-test

```bash
# standalone listens on 8126/8127/8128 (256k Strata on 8140); llama-swap on 8080
curl -s http://127.0.0.1:8080/v1/models | jq -r '.data[].id'
# qwen4-gsq-256k  qwen4-gsq-1m

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-128k","messages":[{"role":"user","content":"Reply with the single word: ready"}],"max_tokens":16,"temperature":0}' \
  | jq -r '.choices[0].message.content'

nvidia-smi --query-gpu=memory.used,memory.free --format=csv
```

Pass criteria: the alias resolves to the context size you asked for (a stale alias silently serving
1M instead of 256k is the failure mode that looks like "it's just slow"), the completion is
coherent, and free VRAM sits where your row of the sizing table says it should. If the process dies
during load instead of answering, you are over budget — lower `--moe-cache-mib` by 512 MiB and
retry.

### Step 5 — Measure your own numbers

Do not trust this repo's tok/s on your hardware; measure the one number that decides the tuning:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen4-256k","messages":[{"role":"user","content":"Write 3 paragraphs about tides."}],
  "max_tokens":160,"temperature":0}' | jq -r '.timings.predicted_per_second'
```

If your build's OpenAI-compatible response has no `timings` object, read the same number from the
server's post-request log line or from `/metrics` (`--metrics` is already in every command).

Then re-run with `--moe-cache-mib` increased by 512 MiB and keep the value that improves decode
while leaving ~250–300 MiB free. That sweep takes a few minutes and is worth more than any formula
here.

---

## 3-profile summary vs. the original 1M baseline

Baseline is the straightforward "one model, one context" recipe: 1M context, `-ub 128`,
all non-expert layers on the GPU, experts split across GPU and CPU with a static layer offload
(`-ot`), **no** dynamic MoE cache, no speculative decoding.

| Metric | 1M baseline (original) | `qwen4-gsq-256k` | `qwen4-gsq-512k` | `qwen4-gsq-1m` |
|---|---|---|---|---|
| `-c` (context) | 1048576 | 262144 | 524288 | 1048576 |
| decode greedy (tok/s) | 30.2 | **84.9** | **67.0** | **39.9** |
| decode `temp 1.0` (tok/s) | 27.7 | **68.7** | **56.2** | **35.1** |
| prefill 4k (tok/s) | — | ~202 | ~250 | ~53 |
| prefill 15.4k uncached (tok/s) | — | — | — | 77.5 |
| `--moe-cache-mib` | none | **5800** | **4600** | **448** |
| MTP speculative decoding | no | yes, `n-max 1` (82.8 % accept) | no | no |
| `-ub` / op-offload / threads | 128 / on / 7 | **64 / on / 7** | **128 / on / 7** | **16 / off / 7** |
| VRAM free at idle | — | **316 MiB** | **286 MiB** | **52–56 MiB** |
| vs. baseline (greedy / stochastic) | 1.0× | **+181 % / +148 %** | **+122 % / +103 %** | **+32 % / +27 %** |

One model identifier, three contexts, one card. `qwen4-gsq-256k` is preloaded at startup because
it is the profile that answers fastest; swapping to `512k` costs ~2 s of proxy path change and
`~25–34 s` of real model load, so the profiles are meant to be selected per workload, not per
request.

---

## Roofline and bottleneck analysis: why the baseline stalled at ~30 tok/s

The baseline was not GPU-bound, and this is the whole insight.

* **Decode moved 10.2 GB/s out of a 57.9 GB/s DRAM budget — 17.6 % utilisation.**
  At 30.2 tok/s and 984 expert `GEMV`s per token, each token must touch ~338 MB of expert weights
  that are *not* in VRAM. 30.2 tok/s × 338 MB ≈ 10.2 GB/s of scattered host-memory traffic.
  The memory subsystem was idling at roughly one sixth of its measured sequential read bandwidth,
  and a third of that gap is simply random-access latency, not a lack of capacity.
* **The CPU was saturated at 92 %** across all 7 threads while issuing those 984 tiny `GEMV`s.
  `IQ2/IQ3` expert tensors dequantise to small tiles; the work per dispatch is far too small to
  hide latency, so the 8-vCPU guest became the serialising resource. Adding GPU headroom cannot
  fix a core-count limit.
* **The RTX 3060 sat ~70 % idle** during decode. With only the dense attention path and the KV
  cache resident, the SMs had nothing to chew on between expert round-trips.
* **PCIe was not the problem.** Gen4 x16 was verified under load; link utilisation stayed far
  below saturation, so the transfers were latency-bound, not width-bound.
* **Disk I/O was negligible**: 0.14–1.2 MiB/s during steady-state decode. The page cache was
  warm and the 38 GiB PLE table was not thrashing. Any slowdown attributed to "disk" was really
  a cold page-cache artefact of the first tokens.

Read together: the baseline was **latency-bound on a CPU-issued, host-resident expert gather**.
The GPU was waiting on the CPU and on DRAM random access, not on compute and not on bandwidth.
Three levers follow directly, and they are exactly the three recipes in this repo:

1. cut the number of host-resident expert reads per token (**dynamic MoE cache in VRAM**),
2. stop wasting the GPU on the prefill path (**`--op-offload`**) — or, at 1M, give the GPU's
   last MiB back to the expert cache (**`--no-op-offload -ub 16`**),
3. cut the number of sequential decode steps (**MTP speculative decoding**, where it fits).

---

## Key optimization takeaways

### Dynamic `--moe-cache-mib` beats static layer offload by 4–9× per MiB

A static `-ot` rule or a lower `--n-cpu-moe` pins a *fixed* set of layers on the GPU whether or
not those experts are ever used by the current prompt. Routing in a 35B-A3B MoE is sparse and
skewed: a given prompt touches a small, stable subset of experts, and the rest of the cache sits
cold.

`--moe-cache-mib N` instead allocates `N` MiB of VRAM as an **LRU expert cache filled by actual
routing**. The same MiB is reused dozens of times per second, across whatever experts the
workload actually needs. Measured on the 512k profile, greedy decode against a no-cache baseline
of **24.9 tok/s**:

| `--moe-cache-mib` | VRAM used | VRAM free | greedy decode | gain over baseline |
|---|---|---|---|---|
| none (static `-ot`) | 7138 MiB | 5150 MiB | 24.9 tok/s | 1.0× |
| 3000 | 10138 MiB | 2150 MiB | 58.6 tok/s | 2.36× |
| 4000 | 11136 MiB | 1152 MiB | 64.5 tok/s | 2.59× |
| 4800 | 11936 MiB | 352 MiB | 67.3 tok/s | 2.70× |
| 5000 | 12134 MiB | 154 MiB | **68.2 tok/s** | 2.74× |

The marginal return per MiB is strongly non-linear and it does **not** saturate where you would
expect: 3000 → 4800 MiB (+1800 MiB, +15 % more VRAM) buys +15 % throughput, while the first
3000 MiB buys +135 %. Below ~2800 MiB the cache is too small to hold a working set and every
token thrashes; above ~5000 MiB the card is out of VRAM and the process dies at load. The sweet
spot is “as much as fits with 300–500 MiB of free VRAM left”, which is why every profile here is
tuned to a target of *idle free VRAM*, not to a target cache size.

For comparison, the static approaches moved far less per MiB spent: the hybrid `-ot` + partial
cache experiments (`-ot ...=CPU` for cheap tensors, `--moe-cache-cpu-share 0.5`) landed at
63–68 tok/s on the same 3600–6100 MiB of VRAM, i.e. equal or worse throughput for more memory
and a much larger configuration surface.

### `--op-offload` doubles-to-triples prefill at 256k/512k — and is forbidden at 1M

`--op-offload` lets the GPU execute the expert `GEMV`/`GEMM` ops whose weights are still in host
memory, pulling tiles over PCIe instead of waiting for the CPU to compute them. Decode barely
moves (the transfers are per-token and latency-dominated), but **prefill is a batched GEMM and
this is exactly where the GPU wins**:

| Profile | `-ub` | `--op-offload` | prefill 4k (tok/s) | TTFT (s) | greedy decode |
|---|---|---|---|---|---|
| 512k | 64 | off | 84.0 | 49.2 | 67.3 |
| 512k | 64 | **on** | **183.0** | **22.6** | 65.5 |
| 512k | 128 | off | 114.5 | 36.0 | 66.7 |
| 512k | 128 | **on** | **240.3** | **17.2** | 66.6 |
| 256k | 64 | off | 81.9 | 50.4 | 25.8 (no cache) |
| 256k | 128 | **on** | **282.6** | **14.6** | 72.3 |
| 256k | 256 | **on** | **319.1** | **12.9** | 71.4 |

That is a 2.2× prefill improvement at 512k/`-ub 128` for ~0 MiB of VRAM and ~0.5 tok/s of decode.
It is the single best trade in the whole project.

At **1M the trade inverts**. The `q4_0` KV cache alone is 9448 MiB, leaving ~2.3 GiB for weights
plus every compute buffer. `-ub 128 --op-offload` no longer fits alongside a usable MoE cache, so
the 1M profile runs **`-ub 16 --no-op-offload`**: prefill drops to ~53 tok/s but the ~268 MiB that
`-ub 16` frees goes into the MoE expert cache instead, which is worth far more on the decode path
that a 1M-context workload actually uses. Verified: 12232 MiB used, **52–56 MiB free**, no OOM.

### MTP speculative decoding: a 2.0–2.4 GiB bet that only pays at 256k

`--spec-type draft-mtp` with `-ctkd q4_0 -ctvd q4_0` uses the model's own multi-token-prediction
head as a draft model. It is not free: the draft KV cache and its working set cost **~2.0–2.4 GiB
of VRAM in the configurations where it is usable** (we measured 1.4 GiB at 256k/`-ub 64` and
2.0 GiB at 512k/`-ub 64`, against 448 MiB total cache at 1M).

* **At 1M it OOMs** — there is no 2 GiB to give. MTP is off.
* **At 512k it breaks even at best, and it costs prefill to get there.** Adding MTP forces the
  cache down from 4600 → 2800 MiB, which drops prefill from 246 → 78 tok/s. Greedy decode gains
  ~1 tok/s (67.0 → 67.2–68.1). Not worth it; MTP is off.
* **At 256k it is a clear win**: +22 % on the stochastic path, with 82.8 % draft acceptance.

MTP also changes the *shape* of the VRAM budget at 256k: the cache ceiling falls from 7200 MiB
(no MTP) to 5800 MiB (with MTP), and 6200 MiB OOMs outright.

#### `--spec-draft-n-max 1` beats `2` under production sampling (interleaved A/B, 26 samples/arm)

Greedy decoding says the opposite, which is why this needed a tiebreaker. Interleaved A/B/A/B
runs, same cache (5800 MiB), same prompt, `temp 1.0 / top-p 0.95 / top-k 20`, 26 samples per arm:

| Arm | acceptance | greedy decode | `temp 1.0` median | `temp 1.0` mean | worst sample |
|---|---|---|---|---|---|
| `--spec-draft-n-max 1` | **82.8 %** | 84.5 tok/s | **68.7 tok/s** | **67.9 tok/s** | 46.9 |
| `--spec-draft-n-max 2` | 70.2 % | **87.0 tok/s** | 67.1 tok/s | 64.0 tok/s | 32.4 |

`n-max 2` looks 3 tok/s faster in greedy mode because drafts are accepted against a deterministic
continuation. Under real sampling, the second draft token is accepted only 70.2 % of the time and
each rejection throws away speculative work plus a batch slot — median drops 1.6 tok/s, mean drops
3.9 tok/s, and the worst case collapses from 46.9 to 32.4 tok/s. **We ship `n-max 1`.** The lesson
generalises: accept-rate measured under greedy is not the number that matters for a serving
profile with non-zero temperature.

### What didn't work

Measured and rejected, in order of how much time they cost:

| Attempt | Result |
|---|---|
| `-ot token_embd.weight=CPU` | Already on the CPU by default — **0 MiB freed**, no effect |
| `-ot per_layer_token_embd=CPU` (PLE offload) | Required for correctness/VRAM, but neutral for speed; it is in every profile |
| `--poll 0` / `--poll 100` | No measurable change in decode or prefill |
| `--prio 2` (elevated process priority) | No measurable change; CPU was already the top process |
| `--moe-cache-cpu-share 0.5` | 63–68 tok/s for 3600–6100 MiB: worse per MiB than the pure VRAM cache |
| `--load-mode mmap+mlock` | Slower first token and more host RAM pinned; `mmap` + lazy mmap wins |
| n-gram speculative modes | No acceptance benefit on this workload; wasted complexity |
| static `-ot` layer offload | The baseline. 24.9 tok/s at 512k — the thing this repo replaces |
| cache > 5200 MiB at 512k / > 6200 MiB at 256k | OOM at load, no graceful degradation |
| `-ub 256` with MTP at 512k | Higher prefill, but the cache has to shrink below the thrash floor |

---

## VRAM budget breakdowns

Measured idle VRAM after load, and the derived KV cost. The KV cache is `q4_0` K+V and works out
to **9448 bytes/token (9.23 KiB/token)**, derived from the no-cache pair
(4776 MiB @ 256k vs 7138 MiB @ 512k, same flags) and confirmed by the 1M profile budget.

### 256k — `qwen4-gsq-256k`

| Component | MiB |
|---|---|
| KV cache, 262144 tok × 9.23 KiB (`q4_0` K+V) | 2362 |
| Dynamic MoE expert cache (`--moe-cache-mib 5800`) | 5800 |
| MTP draft KV + draft working set (`-ctkd/-ctvd q4_0`, `n-max 1`) | ~1400 |
| Dense/expert weights on GPU + compute buffers (`-ub 64`) | ~2410 |
| **Total used** | **11972** |
| **Free at idle** | **316** |

### 512k — `qwen4-gsq-512k`

| Component | MiB |
|---|---|
| KV cache, 524288 tok × 9.23 KiB | 4724 |
| Dynamic MoE expert cache (`--moe-cache-mib 4600`) | 4600 |
| Weights on GPU + compute buffers (`-ub 128`, `--op-offload`) | ~2680 |
| **Total used** | **12002** |
| **Free at idle** | **286** |

### 1M — `qwen4-gsq-1m`

| Component | MiB |
|---|---|
| KV cache, 1048576 tok × 9.23 KiB | 9448 |
| Dynamic MoE expert cache (`--moe-cache-mib 448`) | 448 |
| Weights on GPU + compute buffers (`-ub 16`, `--no-op-offload`) | ~2336 |
| **Total used** | **12232** |
| **Free at idle** | **52–56** |

The 1M column is the honest picture of the hard ceiling: 9448 MiB of KV is 77 % of the card, and
everything else — the weights, the compute buffers, the expert cache — shares 2336 MiB. At 1M the
MoE cache is a 448 MiB rounding error, which is precisely why 1M decodes at 39.9 tok/s while 256k
decodes at 84.9: **the context is eating the cache.** If you need sustained 1M throughput, the
only real fix is a smaller KV per token, not more tuning.

---

## Adapting to your own hardware (sizing formula)

The three profiles are one point on a surface. This section is the surface, derived from the
measured budgets above, so an 8 GB, 12 GB, 16 GB or 24 GB card lands on its own `--moe-cache-mib`
without a sweep of guesses.

### The VRAM equation

Every profile is a single subtraction. In MiB:

```
moe_cache ≈ VRAM_total
          − fixed_gpu_cost          # non-MoE weights + CUDA/driver overhead
          − mtp_cost                # 0 unless --spec-type draft-mtp is on
          − kv_cache                # context × 9.2 MiB per 1k tokens
          − safety_margin           # 250–300, or 60–100 if you squeeze to the limit
```

**Fixed GPU cost (non-MoE weights + CUDA/driver overhead).** `~1.83 GiB` of dense weights — token
embedding stays on the CPU, everything non-expert is on the GPU — plus `~0.5–0.6 GiB` of CUDA
context and driver overhead. Measured end to end, including compute buffers, that is:

| `-ub` | Fixed cost | Note |
|---|---|---|
| 64 | **~2400 MiB** | the default; leaves room for 64-token batches |
| 128 | ~2650 MiB | bigger compute buffers, bought back by `--op-offload` prefill |
| 16 | ~2340 MiB | the 1M profile's squeeze: ~120 MiB back vs. `-ub 64` |

**Context cost.** `KV q4_0` for K and V, plus the DSA indexer and the per-context compute buffers:
**~9.2 MiB per 1k tokens**. That is 9448 bytes/token measured on this model, and it is the
dominant term as context grows:

| Context | KV + indexer + compute | Planning figure |
|---|---|---|
| 32k | 289 MiB | 0.3 GiB |
| 128k | 1179 MiB | 1.2 GiB |
| 256k | 2362 MiB | ~2.5 GiB |
| 512k | 4724 MiB | ~5.0 GiB |
| 1M | 9448 MiB | ~9.4 GiB |

**MTP cost.** `--spec-type draft-mtp -ctkd q4_0 -ctvd q4_0` adds a draft KV cache and its working
set on top of the main KV: **~1.4 GiB at 256k**, **~2.0 GiB at 512k**. Scaling roughly with the
context it drafts into, it is never affordable at 1M on a 12 GB card.

**Safety margin.** Reserve `250–300 MiB` and stop there. Going to `60–100 MiB` is what the 1M
profile does, and it works — but a long prompt then has no room for the last context allocation.
The margin is the difference between a slow answer and a dead process.

### Starting points by VRAM

`--moe-cache-mib` values from the equation above, with `-ub 64` at 128k/256k, `-ub 128` at 512k and
`-ub 16` at 1M. They assume the shipped `-ngl 99 --n-cpu-moe 40` (all expert tensors on the CPU,
everything else on the GPU) and no `mmproj` on the GPU:

| VRAM | 128k | 256k | 256k + MTP | 512k | 1M |
|---|---|---|---|---|---|
| **8 GB** (8192) | ~4300 | ~3100 | ~1700 (below floor, skip MTP) | ~800 (below floor) | does not fit |
| **12 GB** (12288) | ~8400 | **7200** *(measured ceiling)* | **5800** *(shipped)* | **4600** *(shipped)* | **448** *(shipped)* |
| **16 GB** (16384) | ~12500 | ~11300 | ~9900 | ~8700 | ~4500 |
| **24 GB** (24564) | cap | cap | cap | cap | ~12700 |

Reading the table:

* **Only the 12 GB column is measured.** The 8, 16 and 24 GB values come out of the equation above
  and have not been run on hardware — they are starting points for the two-step sweep in
  [Tuning the remaining knobs](#tuning-the-remaining-knobs), not results.
* **Capped rows** are the ones where the arithmetic exceeds the expert weight footprint —
  ~12800 MiB of the 14.47 GiB main GGUF is expert tensors. A cache larger than that holds the whole
  expert set resident and the LRU machinery buys nothing; at that point drop `--n-cpu-moe` toward 0
  and keep the expert tensors statically on the GPU instead of paying for a cache that never misses.
* **8 GB** works at 128k–256k and is where the MoE cache still matters most. 512k leaves ~800 MiB,
  under the ~2800 MiB floor where the cache stops paying, so 512k on 8 GB is a context you can
  allocate but not one you want to decode against. 1M is arithmetically impossible: the KV cache
  alone is 9.2 GiB.
* **12 GB** rows marked *(measured)* are the shipped profiles, verified to the MiB — use them as a
  calibration check for the model, not as an estimate.
* The 24 GB / 1M cell is the interesting one: 12.4 GiB of cache is essentially the whole expert
  set, which is what "1M context on a 24 GB card" actually looks like.

Solve for context instead when that is the constraint:

```
max_context_k ≈ (VRAM_total − fixed_cost − cache_floor) / 9.2      # cache_floor ≈ 2800
```

At 8 GB: `(8192 − 2400 − 2800) / 9.2 ≈ 325k`, i.e. stay at 256k. At 12 GB: `≈ 770k`, which is why
512k is the balanced profile and 1M is the profile that trades the cache away (448 MiB, still
39.9 tok/s against 30.2 for no cache at all).

**Worked example — 16 GB card, 512k context, MTP off:**

```
16384 − 2650 (fixed, -ub 128) − 4724 (512k KV) − 300 (margin) ≈ 8710 MiB
→ --moe-cache-mib 8600, then sweep ±512
```

### Tuning the remaining knobs

`--moe-cache-mib` gets you to the edge; these decide what the last few hundred MiB are worth.

**`--moe-cache-mib`** — increase in **256–512 MiB steps** from the table value. Stop when the load
aborts (the fork's fit check refuses a profile that cannot allocate its context) or when free VRAM
after load drops below ~250–300 MiB. Only push to 60–100 MiB free when context, not throughput, is
the thing you are buying — that is the 1M profile's trade and it is verified at 52–56 MiB free.
Past the knee each 512 MiB is worth 1–3 % decode; the first 3000 MiB were worth 135 %.

**`--op-offload` and `-ub`** — prefill is a batched GEMM and this is where the GPU wins: 2.2× at
512k/`-ub 128` for ~0 MiB and ~0.5 tok/s of decode. So:

* **≥500 MiB of headroom** → `--op-offload`, and `-ub 64` or `128` (128 if the row allows it,
  64 otherwise, 256 when prefill dominates and the cache is already comfortable).
* **At the absolute VRAM limit** → `--no-op-offload -ub 16`. This is worth ~268 MiB back into the
  cache, which on a long-context decode path is worth far more than the prefill it costs.

The crossover is not a formula, it is the same subtraction: whichever option leaves you above the
2800 MiB cache floor wins.

**`-t`** — start at the number of **physical cores** (`lscpu -p=Core | grep -v '^#' | sort -u | wc -l`),
leaving at least one core free for the CUDA feeder thread. In a VM, use `vCPUs − 1`. This machine
ran 7 of 8 vCPUs. More threads than physical cores makes the expert `GEMV` dispatch slower, not
faster; fewer underfeeds it.

**`--spec-type draft-mtp`** — enable only if, after reserving the MTP cost, `--moe-cache-mib` can
still be **≥3.5–4 GiB**. That rule reproduces every measurement here: it passes at 256k on 12 GB
(5800 MiB cache, +22 % stochastic) and fails at 1M (OOM) and 512k (cache drops 4600 → 2800 MiB,
prefill 246 → 78 tok/s, decode +1 tok/s).

Then pick the draft length by sampling, not by greed:

* `--spec-draft-n-max 1` for any `temp > 0` — 82.8 % acceptance, 68.7 tok/s median under
  `temp 1.0`.
* `--spec-draft-n-max 2` only for `temp 0` — 3 tok/s faster greedy, worse on every stochastic arm.

---

## Ready-to-run standalone commands

All three assume:

```
BIN=/opt/llama/llama-cpp-qwen4-opt-sm86-znver4/llama-server
M=/models-cache/qwen4-gsq-rco/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
PLE=/models-cache/qwen4-gsq-rco/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
MMPROJ=/models-cache/qwen4-gsq-rco/mmproj-Qwen4-35B-A3B-BF16.gguf
```

`BIN` is this machine's build of the fork; use yours. `--moe-cache-mib` is the only value that
should change between cards — take it from [Starting points by VRAM](#starting-points-by-vram).
Without vision, delete `--mmproj "$MMPROJ" --no-mmproj-offload` from all three.

Common flags (identical in all three profiles, and the reason each one loads at all):

```
--ple "$PLE" --mmproj "$MMPROJ" --no-mmproj-offload
-ot per_layer_token_embd=CPU -lm mmap -lzm on --cache-ram 0
-ngl 99 --n-cpu-moe 40 -fa on --jinja -np 1 -ctk q4_0 -ctv q4_0 -b 2048 -t 7
```

### 256k — fastest profile (84.9 tok/s greedy, ~202 tok/s prefill)

```bash
"$BIN" -m "$M" \
  --ple "$PLE" --mmproj "$MMPROJ" --no-mmproj-offload \
  -ot per_layer_token_embd=CPU -lm mmap -lzm on --cache-ram 0 \
  -ngl 99 --n-cpu-moe 40 -c 262144 -fa on --jinja -np 1 \
  -ctk q4_0 -ctv q4_0 -b 2048 -ub 64 -t 7 \
  --op-offload --moe-cache-mib 5800 \
  --spec-type draft-mtp -ctkd q4_0 -ctvd q4_0 --spec-draft-n-max 1 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --presence-penalty 0.0 --repeat-penalty 1.0 \
  --metrics --alias qwen4-256k --host 127.0.0.1 --port 8126
```

### 512k — balanced (67.0 tok/s greedy, ~250 tok/s prefill)

```bash
"$BIN" -m "$M" \
  --ple "$PLE" --mmproj "$MMPROJ" --no-mmproj-offload \
  -ot per_layer_token_embd=CPU -lm mmap -lzm on --cache-ram 0 \
  -ngl 99 --n-cpu-moe 40 -c 524288 -fa on --jinja -np 1 \
  -ctk q4_0 -ctv q4_0 -b 2048 -ub 128 -t 7 \
  --op-offload --moe-cache-mib 4600 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --presence-penalty 0.0 --repeat-penalty 1.0 \
  --metrics --alias qwen4-512k --host 127.0.0.1 --port 8127
```

### 1M — full context (39.9 tok/s greedy)

```bash
"$BIN" -m "$M" \
  --ple "$PLE" --mmproj "$MMPROJ" --no-mmproj-offload \
  -ot per_layer_token_embd=CPU -lm mmap -lzm on --cache-ram 0 \
  -ngl 99 --n-cpu-moe 40 -c 1048576 -fa on --jinja -np 1 \
  -ctk q4_0 -ctv q4_0 -b 2048 -ub 16 -t 7 \
  --no-op-offload --moe-cache-mib 448 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --presence-penalty 0.0 --repeat-penalty 1.0 \
  --metrics --alias qwen4-1m --host 127.0.0.1 --port 8128
```

Sanity check after load: `nvidia-smi --query-gpu=memory.used,memory.total --format=csv`. You want
300–500 MiB free on 256k/512k and 50–60 MiB free on 1M. Anything less than ~40 MiB free and the
next long prompt will OOM the context allocation.

---

## `llama-swap` usage

[`config/llama-swap.yaml`](config/llama-swap.yaml) is a drop-in with the two deployed profiles,
`qwen4-gsq-256k` preloaded at startup and capacity routing on a single 12200 MiB pool:

```bash
llama-swap --config config/llama-swap.yaml --listen 127.0.0.1:8080
curl -s http://127.0.0.1:8080/v1/models | jq -r '.data[].id'
# qwen4-gsq-256k  qwen4-gsq-1m
```

The API is OpenAI-compatible, so you just pick the profile by model name — `qwen4-256k`,
`qwen4-strata-256k`, `qwen4-wave7`, `qwen4-1m` and the `qwen4-gsq-128k` / `qwen4-128k` /
`qwen4-strata-128k` / `qwen4-gsq-rco*` aliases all resolve. The `qwen4-gsq-128k` name is kept for
compatibility only: it serves the same **262144** tokens, one slot, with DFlash2. `ttl: 0` keeps it
resident until eviction; `evict_cost: 150` makes the fast profile the
last to be evicted. The three-context profile set (256k / 512k / 1M) in the tables below is the
previous layout; see [Deployed MVP](#deployed-mvp-verified-2026-12-12-wave-7).

### Live swap behaviour (measured)

| Transition | Proxy swap | Model load | Decode after swap (greedy / `temp 1.0`) | VRAM free |
|---|---|---|---|---|
| startup → 256k (preloaded) | 1.0 s | 14.5 s | 81.5 / 59.7 tok/s | 316 MiB |
| 256k → 512k | 2.0 s | 37.3 s | 66.4 / 52.8 tok/s | 286 MiB |
| 512k → 1M | 37.1 s | 37.0 s | 34.9 / 33.0 tok/s | 52 MiB |
| 1M → 256k | 2.0 s | 42.1 s | 84.9 / 60.2 tok/s | 316 MiB |

Swap costs **~25–34 s** wall clock in practice (model unload + 14.5 GiB weight load + KV
allocation + PLE table warm-up), and the first request after a swap absorbs it. The first sample
of every arm is a cold outlier (24–33 tok/s) — exclude it from any latency budget. Answers stayed
coherent across all four transitions, and the alias path (`qwen4-gsq-rco` → 1M profile) resolved
correctly, which is the failure mode worth checking: a stale alias silently serving the wrong
context size is much easier to ship than an OOM.

If you see the load fail rather than the request fail, you are ~50 MiB over budget. Two safer
variants, both computed from the measured VRAM curve above and worth verifying on your own card:

* `--moe-cache-mib 384` at 1M → ~222 MiB free, at the cost of a slightly smaller expert cache.
* `-ub 32 --moe-cache-mib 320` at 1M → still ~200 MiB free, and faster 4k prefill than `-ub 16`.

---

## Reproduction notes

* All numbers are medians of ≥ 6 samples, 160 generated tokens per sample, 255-token prompt,
  after one warm-up run; `temp 1.0` arms use `top-p 0.95 / top-k 20 / min-p 0`. The A/B tiebreaker
  used 26 samples per arm across three interleaved runs.
* Prefill is measured as `pp` from the server's own timings on a ~4k-token prompt unless stated
  otherwise; the 15.4k figure is an uncached stress run (`cache_prompt: false`).
* Each configuration was loaded in a fresh process; VRAM was sampled with NVML during greedy,
  sampling and prefill phases, and the reported free VRAM is the *minimum* observed.
* The sizing equation in [Adapting to your own hardware](#adapting-to-your-own-hardware-sizing-formula)
  is fitted to the measured 12 GB budgets (fixed GPU cost, 9.2 MiB of KV per 1k tokens, the MTP
  cost at 256k/512k) and reproduces all three shipped cache values to within ~30 MiB. Its 8, 16 and
  24 GB rows are extrapolations and untested.
* Full tables, including the rejected arms and the OOM cases: [`benchmarks/results.md`](benchmarks/results.md).
* The wave-7 numbers (§9.12) come from three harnesses that ship in this repo, all of them graded by
  execution rather than by reading a reply: [`benchmarks/wave7_shootout.py`](benchmarks/wave7_shootout.py)
  for the speed ladder, needle recall, coding `pass@1` and the tool-calling contract;
  [`benchmarks/quality_battery.py`](benchmarks/quality_battery.py) for the eight graded tasks; and
  [`benchmarks/vision_gate.py`](benchmarks/vision_gate.py) for the picture gate. Each has a
  `--self-check` (or draws its own test image) so you can prove the references are satisfiable
  before you blame a model. Perplexity was measured with `llama.cpp`'s own `perplexity` on
  WikiText-2, `n_ctx 512`, 30 chunks, `batch 2048`, `n_seq 4` — identical for both models compared.

## License

MIT — see [LICENSE](LICENSE).
