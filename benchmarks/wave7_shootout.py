#!/usr/bin/env python3
"""wave7_shootout.py - objective speed + quality + long-context shootout for any
OpenAI-compatible endpoint (Strata q4-lite, Strata GGML, llama.cpp llama-server).

The point of this harness is that no number in it comes from "how the output looked".
Every quality claim is an automated pass/fail:

  * Q1 needle-in-a-haystack at 100k (and 200k when the window allows) - exact string match
  * Q2 six self-verifying coding/bug-fix problems - the reply's Python block is written to
       a temp dir and executed against hidden unit tests in a subprocess with a timeout,
       giving an objective pass@1 of X/6
  * Q3 the S2 serving contract - non-stream tool_calls, streamed tool-call delta
       reassembly, multi-turn `tool` role round-trip against a fabricated tool result,
       and schema-validated JSON output

Speed is measured on the client side from streamed SSE so every engine is treated the
same way: TTFT is the first content/reasoning/tool-call delta, decode tok/s is
(completion_tokens - 1) / (end - ttft), and prefill tok/s is prompt_tokens / TTFT (the
engine's own `timings.prompt_per_second` is reported alongside when it exists).

Telemetry: min free VRAM plus peak watts/Celsius sampled from any command that prints
numbers (default: nvidia-smi CSV), and a draft-acceptance rate taken either from the
engine's per-response `timings.draft_n` / `draft_n_accepted` or from a Strata `/metrics`
delta over the case window.

Examples:
    # llama-server on :8080, 128k window, save a report
    ./wave7_shootout.py --name llama-q4 --base-url http://127.0.0.1:8080 \\
        --model qwen4-128k --max-ctx 131072 --out-json /tmp/llama.json \\
        --nvml-cmd '/usr/bin/nvidia-smi --query-gpu=memory.free,power.draw,temperature.gpu --format=csv,noheader,nounits'

    # Strata behind llama-swap, with its control-plane /metrics for draft acceptance
    ./wave7_shootout.py --name strata-q4lite --base-url http://127.0.0.1:8140 \\
        --model qwen4-spark --max-ctx 131072 --metrics-url http://127.0.0.1:8140/metrics

    # what would run, without touching the network
    ./wave7_shootout.py --max-ctx 262144 --dry-run

    # prove the hidden unit tests themselves are satisfiable (no endpoint needed)
    ./wave7_shootout.py --self-check
"""

import argparse
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

VERSION = 1
HARNESS = "wave7_shootout"

# Measured on the target tokenizers at 3.33 chars/token; 3.25 leaves ~3% headroom so a
# "120k" prompt lands at ~117k-118k real tokens instead of overshooting 131072.
CHARS_PER_TOKEN = 3.25
DEFAULT_TIMEOUT = 1800
CODE_TIMEOUT = 20

# --------------------------------------------------------------------------- utilities


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def fmt(value, nd=1):
    if value is None:
        return "-"
    if isinstance(value, float):
        return ("%." + str(nd) + "f") % value
    return str(value)


def median(values):
    vals = [v for v in values if v is not None]
    return round(statistics.median(vals), 2) if vals else None


# --------------------------------------------------------------------------- HTTP


class HttpError(Exception):
    def __init__(self, status, body, url):
        Exception.__init__(self, "HTTP %s from %s: %s" % (status, url, body[:300]))
        self.status = status
        self.body = body
        self.url = url


def _headers(api_key, accept=None):
    hdrs = {"Content-Type": "application/json"}
    if accept:
        hdrs["Accept"] = accept
    if api_key:
        hdrs["Authorization"] = "Bearer " + api_key
    return hdrs


def http_get(url, api_key=None, timeout=30):
    req = urllib.request.Request(url, headers=_headers(api_key), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise HttpError(exc.code, exc.read().decode("utf-8", "replace"), url)
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"__raw": raw}


def _open_stream(url, payload, api_key, timeout):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=_headers(api_key, "text/event-stream"),
                                 method="POST")
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise HttpError(exc.code, exc.read().decode("utf-8", "replace"), url)


def _num(value):
    return value if isinstance(value, (int, float)) else None


def _normalize_usage(usage):
    usage = usage or {}
    prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
    completion = usage.get("completion_tokens", usage.get("output_tokens"))
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": usage.get("total_tokens"), "raw": usage}


def _timings_of(obj):
    for key in ("timings", "timing"):
        block = obj.get(key)
        if isinstance(block, dict):
            return block
    return None


def _draft_of(timings):
    if not timings:
        return None
    offered = _num(timings.get("draft_n", timings.get("drafts_offered")))
    accepted = _num(timings.get("draft_n_accepted", timings.get("drafts_accepted")))
    if offered is None and accepted is None:
        return None
    rate = round(accepted / offered, 4) if offered else None
    return {"offered": offered, "accepted": accepted, "accept_rate": rate}


def parse_tool_calls(finished):
    """finished: list of {id, name, arguments} accumulated from a stream or a message."""
    out = []
    for tc in finished:
        args = tc.get("arguments") or ""
        parsed, err = None, None
        if args.strip():
            try:
                parsed = json.loads(args)
            except json.JSONDecodeError as exc:
                err = str(exc)
        out.append({"id": tc.get("id"), "name": tc.get("name"), "arguments": args,
                    "args": parsed, "args_error": err})
    return out


def chat(base_url, model, messages, max_tokens=256, temperature=0.0, stream=True, tools=None,
         tool_choice=None, response_format=None, timeout=DEFAULT_TIMEOUT, api_key=None,
         seed=None, extra=None):
    """One request. Never raises for endpoint-side problems; returns ok=False + error."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
               "temperature": temperature, "stream": stream}
    if seed is not None:
        payload["seed"] = seed
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
    if response_format:
        payload["response_format"] = response_format
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if extra:
        payload.update(extra)

    result = {"ok": False, "error": None, "http_status": None, "stream": stream,
              "ttft_s": None, "ttft_source": None, "total_s": None,
              "prompt_tokens": None, "completion_tokens": None,
              "decode_tps": None, "prefill_tps": None, "engine_prefill_tps": None,
              "engine_decode_tps": None, "finish_reason": None, "text": "",
              "reasoning": "", "tool_calls": [], "usage": {}, "timings": {},
              "draft": None, "n_chunks": 0}

    attempts = [payload]
    if stream:
        # Some servers reject stream_options outright; retry once without it.
        reduced = json.loads(json.dumps(payload))
        reduced.pop("stream_options", None)
        attempts.append(reduced)

    last_error = None
    for index, attempt in enumerate(attempts):
        try:
            if stream:
                return _chat_stream(url, attempt, api_key, timeout, result)
            return _chat_blocking(url, attempt, api_key, timeout, result)
        except HttpError as exc:
            result["http_status"] = exc.status
            last_error = str(exc)
            if exc.status in (400, 422) and index == 0 and len(attempts) > 1:
                continue
            break
        except Exception as exc:  # noqa: BLE001 - resets, timeouts, truncated JSON
            last_error = "%s: %s" % (type(exc).__name__, exc)
            break
    result["error"] = last_error
    return result


def _finish(result, start, end, prompt_tokens, completion_tokens, n_chunks):
    result["total_s"] = round(end - start, 3)
    result["prompt_tokens"] = prompt_tokens
    result["completion_tokens"] = completion_tokens
    ttft = result["ttft_s"]
    if prompt_tokens and ttft:
        result["prefill_tps"] = round(prompt_tokens / ttft, 1)
    if completion_tokens and ttft and (end - start) > ttft:
        result["decode_tps"] = round((completion_tokens - 1) / ((end - start) - ttft), 2)
    timings = result.get("timings") or {}
    if _num(timings.get("prompt_per_second")):
        result["engine_prefill_tps"] = round(float(timings["prompt_per_second"]), 1)
    if _num(timings.get("predicted_per_second")):
        result["engine_decode_tps"] = round(float(timings["predicted_per_second"]), 2)
    result["n_chunks"] = n_chunks
    result["ok"] = True
    return result


def _chat_blocking(url, payload, api_key, timeout, result):
    start = time.perf_counter()
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=_headers(api_key), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise HttpError(exc.code, exc.read().decode("utf-8", "replace"), url)
    end = time.perf_counter()
    obj = json.loads(raw or "{}")
    choice = (obj.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    result["finish_reason"] = choice.get("finish_reason")
    result["text"] = message.get("content") or ""
    result["reasoning"] = message.get("reasoning_content") or message.get("reasoning") or ""
    tcs = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        tcs.append({"id": tc.get("id"), "name": fn.get("name"),
                    "arguments": fn.get("arguments") or ""})
    result["tool_calls"] = parse_tool_calls(tcs)
    timings = _timings_of(obj)
    if timings:
        result["timings"] = timings
        result["draft"] = _draft_of(timings)
    usage = _normalize_usage(obj.get("usage"))
    result["usage"] = usage["raw"]
    return _finish(result, start, end, usage["prompt_tokens"], usage["completion_tokens"], 0)


def _chat_stream(url, payload, api_key, timeout, result):
    start = time.perf_counter()
    text, reasoning = [], []
    pending = {}
    usage = {"prompt_tokens": None, "completion_tokens": None}
    n_chunks = 0
    ttft = None
    resp = _open_stream(url, payload, api_key, timeout)
    try:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            n_chunks += 1
            if obj.get("usage"):
                norm = _normalize_usage(obj["usage"])
                usage["prompt_tokens"] = norm["prompt_tokens"] or usage["prompt_tokens"]
                usage["completion_tokens"] = (norm["completion_tokens"]
                                              or usage["completion_tokens"])
                result["usage"] = obj["usage"]
            timings = _timings_of(obj)
            if timings:
                result["timings"] = timings
                draft = _draft_of(timings)
                if draft:
                    result["draft"] = draft
            choice = (obj.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if choice.get("finish_reason"):
                result["finish_reason"] = choice["finish_reason"]
            content = delta.get("content") or ""
            think = (delta.get("reasoning_content") or delta.get("reasoning")
                     or delta.get("reasoning_text") or "")
            tool_delta = delta.get("tool_calls") or []
            if content:
                text.append(content)
            if think:
                reasoning.append(think)
            for tc in tool_delta:
                idx = tc.get("index", 0)
                slot = pending.setdefault(idx, {"id": None, "name": None, "arguments": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name") and not slot["name"]:
                    slot["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]
            if ttft is None and (content or think or tool_delta):
                ttft = time.perf_counter() - start
                if content:
                    result["ttft_source"] = "content"
                elif think:
                    result["ttft_source"] = "reasoning"
                else:
                    result["ttft_source"] = "tool_call"
    finally:
        try:
            resp.close()
        except Exception:  # noqa: BLE001
            pass
    end = time.perf_counter()
    result["ttft_s"] = round(ttft, 4) if ttft else None
    result["text"] = "".join(text)
    result["reasoning"] = "".join(reasoning)
    result["tool_calls"] = parse_tool_calls([pending[i] for i in sorted(pending)])
    completion = usage["completion_tokens"]
    if completion is None:
        completion = len(text) if text else (len(reasoning) if reasoning else None)
    return _finish(result, start, end, usage["prompt_tokens"], completion, n_chunks)


# --------------------------------------------------------------------------- prompts

WORDS = ("ledger crates bay operator archive manifest pallet gauge quota shipment depot "
         "freight tally intake yard dock consignment invoice audit batch variance").split()


def make_prose(target_tokens, seed=7, topic="ledger"):
    """Deterministic filler whose length tracks the target token count at CHARS_PER_TOKEN."""
    target_chars = max(64, int(target_tokens * CHARS_PER_TOKEN))
    rng = random.Random(seed)
    parts = []
    size = 0
    i = 0
    while size < target_chars:
        i += 1
        sentence = ("Record %d of the %s archive lists %d units at %d.%02d percent "
                    "utilisation; the %s noted %s and moved %d crates to bay %s."
                    % (i, topic, rng.randint(10, 9999), rng.randint(1, 99), rng.randint(0, 99),
                       rng.choice(WORDS[:-1]), rng.choice(WORDS[:-1]), rng.randint(1, 40),
                       rng.choice("ABCDEFGH")))
        parts.append(sentence)
        size += len(sentence) + 1
    prose = " ".join(parts)[:target_chars]
    if " " in prose:
        prose = prose.rsplit(" ", 1)[0]
    return prose


SHORT_QUESTION = ("In one sentence, state what kind of records the archive above contains "
                  "and how many bays it mentions.")

CODE_MODULE = '''
"""inventory_sync.py - pull inventory snapshots and reconcile them against the ledger."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from typing import Any, Dict, Iterable, List, Optional


class SyncError(RuntimeError):
    """Raised when a remote snapshot cannot be reconciled with the local ledger."""


@dataclasses.dataclass(frozen=True)
class Crate:
    crate_id: str
    bay: str
    units: int
    weight_kg: float

    def fingerprint(self) -> str:
        payload = "%s:%s:%d:%.3f" % (self.crate_id, self.bay, self.units, self.weight_kg)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


@dataclasses.dataclass
class BayState:
    bay: str
    units: int = 0
    weight_kg: float = 0.0
    seen: List[str] = dataclasses.field(default_factory=list)

    def add(self, crate: Crate) -> None:
        self.units += crate.units
        self.weight_kg += crate.weight_kg
        self.seen.append(crate.crate_id)

    def merge(self, other: "BayState") -> "BayState":
        self.units += other.units
        self.weight_kg += other.weight_kg
        self.seen.extend(other.seen)
        return self


def parse_crate(raw: Dict[str, Any]) -> Crate:
    missing = [k for k in ("crate_id", "bay", "units", "weight_kg") if k not in raw]
    if missing:
        raise SyncError("crate missing fields: %s" % ", ".join(missing))
    units = raw["units"]
    if not isinstance(units, int) or units < 0:
        raise SyncError("crate %r has invalid units %r" % (raw.get("crate_id"), units))
    return Crate(str(raw["crate_id"]), str(raw["bay"]), units, float(raw["weight_kg"]))


def parse_snapshot(payload: str) -> List[Crate]:
    try:
        doc = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise SyncError("snapshot is not valid JSON: %s" % exc)
    rows = doc.get("crates") if isinstance(doc, dict) else doc
    if not isinstance(rows, list):
        raise SyncError("snapshot has no crate list")
    return [parse_crate(row) for row in rows]


class Ledger:
    """Local view of the warehouse bays, keyed by bay name."""

    def __init__(self) -> None:
        self.bays: Dict[str, BayState] = {}
        self.applied: Dict[str, str] = {}

    def apply(self, crate: Crate) -> bool:
        fingerprint = crate.fingerprint()
        if self.applied.get(crate.crate_id) == fingerprint:
            return False
        self.applied[crate.crate_id] = fingerprint
        state = self.bays.setdefault(crate.bay, BayState(crate.bay))
        state.add(crate)
        return True

    def apply_all(self, crates: Iterable[Crate]) -> int:
        return sum(1 for crate in crates if self.apply(crate))

    def totals(self) -> Dict[str, Dict[str, float]]:
        return {name: {"units": st.units, "weight_kg": round(st.weight_kg, 3)}
                for name, st in sorted(self.bays.items())}


def reconcile(local: Ledger, remote: Ledger) -> Dict[str, Any]:
    report: Dict[str, Any] = {"only_local": [], "only_remote": [], "mismatched": []}
    for name in sorted(set(local.bays) | set(remote.bays)):
        left = local.bays.get(name)
        right = remote.bays.get(name)
        if left is None:
            report["only_remote"].append(name)
            continue
        if right is None:
            report["only_local"].append(name)
            continue
        if (left.units, round(left.weight_kg, 3)) != (right.units, round(right.weight_kg, 3)):
            report["mismatched"].append({"bay": name, "local": left.units,
                                         "remote": right.units})
    report["in_sync"] = not any(report[k] for k in ("only_local", "only_remote", "mismatched"))
    return report


def retry(times: int, delay: float = 0.05):
    """Retry decorator used by the transport below."""

    def decorate(fn):
        def wrapper(*args, **kwargs):
            last = None
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except SyncError as exc:
                    last = exc
                    time.sleep(delay * (attempt + 1))
            raise last

        return wrapper

    return decorate


class SnapshotClient:
    """Very small transport stand-in, so the module imports without a network."""

    def __init__(self, endpoint: str, timeout: float = 2.0) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.calls: List[str] = []

    @retry(3)
    def fetch(self, bay: Optional[str] = None) -> List[Crate]:
        self.calls.append(bay or "*")
        if not self.endpoint:
            raise SyncError("no endpoint configured")
        snapshot = SNAPSHOTS.get(bay or "default")
        if snapshot is None:
            raise SyncError("unknown snapshot %r" % bay)
        return parse_snapshot(snapshot)

    def fetch_all(self, bays: Iterable[str]) -> List[Crate]:
        out: List[Crate] = []
        for bay in bays:
            out.extend(self.fetch(bay))
        return out


SNAPSHOTS = {
    "default": '{"crates": [{"crate_id": "c1", "bay": "A", "units": 4, "weight_kg": 12.5}]}',
    "A": '{"crates": [{"crate_id": "c2", "bay": "A", "units": 7, "weight_kg": 9.0}]}',
    "B": '{"crates": [{"crate_id": "c3", "bay": "B", "units": 1, "weight_kg": 40.0}]}',
}
'''

CODE_EDIT_REQUEST = """
The module above is inventory_sync.py from our warehouse service. Two things are needed:

1. Refactor Ledger.apply so a crate can be re-applied with a changed unit count (today the
   fingerprint check silently drops it), without breaking idempotency for identical crates.
2. Add a function `audit_bays(crates)` that returns a dict mapping each bay name to
   {"units": int, "weight_kg": float, "crate_count": int}, sorted by bay name.

Keep the public API otherwise unchanged, keep it dependency-free, and return the complete
edited module in a single ```python block. Do not include tests or example usage.
"""


def build_code_edit_prompt(target_tokens):
    head = ("You are given a Python module and a change request.\n\n=== inventory_sync.py "
            "===\n" + CODE_MODULE + "\n=== end of module ===\n" + CODE_EDIT_REQUEST)
    head_tokens = int(len(head) / CHARS_PER_TOKEN)
    if head_tokens >= target_tokens:
        return head
    pad = ("Earlier context, from the service's design notes; it describes the deployment the "
           "module above runs in.\n\n")
    pad += make_prose(target_tokens - head_tokens, seed=11, topic="service")
    return pad + "\n\n" + head


# --------------------------------------------------------------------------- telemetry


class GpuSampler(threading.Thread):
    """Samples any command that prints numbers: free MiB, watts, Celsius (in that order)."""

    def __init__(self, command, interval=0.1):
        threading.Thread.__init__(self, daemon=True)
        self.command = command
        self.interval = interval
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.samples = 0
        self.last = None
        self.global_min_free = None
        self.global_peak_w = None
        self.global_peak_c = None
        self._case_min_free = None
        self._case_peak_w = None
        self._case_peak_c = None

    def _sample(self):
        try:
            out = subprocess.run(self.command, shell=True, capture_output=True, text=True,
                                 timeout=5).stdout
        except Exception:  # noqa: BLE001
            return None
        nums = re.findall(r"-?\d+(?:\.\d+)?", out.replace(",", " "))
        if not nums:
            return None
        vals = [float(n) for n in nums]
        return vals[0], (vals[1] if len(vals) > 1 else None), (vals[2] if len(vals) > 2 else None)

    def run(self):
        while not self._stop.is_set():
            got = self._sample()
            if got:
                free, watts, temp = got
                with self._lock:
                    self.samples += 1
                    self.last = (free, watts, temp)
                    self.global_min_free = _min_of(self.global_min_free, free)
                    self._case_min_free = _min_of(self._case_min_free, free)
                    if watts is not None:
                        self.global_peak_w = _max_of(self.global_peak_w, watts)
                        self._case_peak_w = _max_of(self._case_peak_w, watts)
                    if temp is not None:
                        self.global_peak_c = _max_of(self.global_peak_c, temp)
                        self._case_peak_c = _max_of(self._case_peak_c, temp)
            self._stop.wait(self.interval)

    def reset_case(self):
        # Seed the window with the last sample: a short case can finish inside one interval.
        with self._lock:
            free, watts, temp = self.last or (None, None, None)
            self._case_min_free = free
            self._case_peak_w = watts
            self._case_peak_c = temp

    def case_window(self):
        with self._lock:
            return {"vram_free_mib_min": self._case_min_free,
                    "gpu_w_peak": self._case_peak_w,
                    "gpu_c_peak": self._case_peak_c}

    def stop(self):
        self._stop.set()
        self.join(timeout=5)


def _min_of(current, value):
    return value if current is None else min(current, value)


def _max_of(current, value):
    return value if current is None else max(current, value)


class MetricsSnap:
    """Delta over a JSON /metrics endpoint that exposes a per-request list."""

    def __init__(self, url, api_key=None):
        self.url = url
        self.api_key = api_key

    def snapshot(self):
        if not self.url:
            return None
        try:
            doc = http_get(self.url, self.api_key, timeout=20)
        except Exception:  # noqa: BLE001
            return None
        requests = doc.get("requests")
        if isinstance(requests, list):
            return {"ids": {r.get("id") for r in requests}, "totals": self._totals(requests),
                    "count": len(requests)}
        return None

    def _new_requests(self, before, after):
        if not before or not after or not after.get("count"):
            return None
        new_ids = after["ids"] - before["ids"]
        if not new_ids:
            return None
        try:
            doc = http_get(self.url, self.api_key, timeout=20)
        except Exception:  # noqa: BLE001
            return None
        return [r for r in (doc.get("requests") or []) if r.get("id") in new_ids]

    @staticmethod
    def _totals(requests):
        return {
            "drafts_offered": sum(r.get("drafts_offered") or 0 for r in requests),
            "drafts_accepted": sum(r.get("drafts_accepted") or 0 for r in requests),
            "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in requests),
            "decode_tok_s": median([r.get("decode_tok_s") for r in requests]),
        }

    def delta(self, before, after):
        new = self._new_requests(before, after)
        if new is None:
            return None
        totals = self._totals(new)
        offered = totals["drafts_offered"]
        accepted = totals["drafts_accepted"]
        totals["accept_rate"] = round(accepted / offered, 4) if offered else None
        totals["requests"] = len(new)
        return totals


# --------------------------------------------------------------------------- speed cases

LADDER = [
    ("c1_short", 2000, 256, "~2k prose prompt, summary"),
    ("c1_code_edit", 4000, 256, "~4k code-edit prompt (200-line module + refactor)"),
    ("c1_16k", 16000, 256, "~16k prose prompt"),
    ("c1_64k", 64000, 128, "~64k prose prompt"),
    ("c1_128k", 120000, 128, "~120k prose prompt, inside 131072"),
    ("c1_256k", 240000, 128, "~240k prose prompt (needs --max-ctx 262144)"),
]
CONCURRENT = ("c2_concurrent", 8000, 256, "2 simultaneous ~8k prompts")


def plan_ladder(max_ctx, only=None, skip=None):
    wanted = list(LADDER)
    wanted.append(CONCURRENT)
    out = []
    for name, prompt_tokens, max_tokens, note in wanted:
        if only and name not in only:
            continue
        if skip and name in skip:
            continue
        streams = 2 if name == "c2_concurrent" else 1
        needed = prompt_tokens + max_tokens + 1024
        if needed > max_ctx:
            out.append({"name": name, "status": "skip", "note": note,
                        "reason": "needs ~%d tokens > --max-ctx %d" % (needed, max_ctx)})
            continue
        out.append({"name": name, "status": "run", "note": note,
                    "prompt_tokens": prompt_tokens, "max_tokens": max_tokens,
                    "streams": streams})
    return out


def build_speed_messages(name, prompt_tokens):
    if name == "c1_code_edit":
        return [{"role": "user", "content": build_code_edit_prompt(prompt_tokens)}]
    prose = make_prose(prompt_tokens, seed=len(name), topic="ledger")
    return [{"role": "user", "content": prose + "\n\n" + SHORT_QUESTION}]


def flatten_streams(results):
    streams = []
    for res in results:
        streams.append({
            "ok": res["ok"], "error": res["error"], "http_status": res["http_status"],
            "ttft_s": res["ttft_s"], "ttft_source": res["ttft_source"],
            "total_s": res["total_s"], "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "prefill_tps": res["prefill_tps"], "decode_tps": res["decode_tps"],
            "engine_prefill_tps": res["engine_prefill_tps"],
            "engine_decode_tps": res["engine_decode_tps"],
            "finish_reason": res["finish_reason"], "draft": res["draft"],
            "n_chunks": res["n_chunks"],
        })
    ok = [s for s in streams if s["ok"]]
    out = {"per_stream": streams, "ok": bool(ok) and len(ok) == len(streams)}
    if not ok:
        out["error"] = streams[0]["error"] if streams else "no result"
        return out
    out["prompt_tokens"] = ok[0]["prompt_tokens"]
    out["completion_tokens"] = sum(s["completion_tokens"] or 0 for s in ok)
    out["ttft_s"] = ok[0]["ttft_s"]
    out["prefill_tps"] = ok[0]["prefill_tps"]
    if len(ok) == 1:
        out["decode_tps"] = ok[0]["decode_tps"]
        out["total_s"] = ok[0]["total_s"]
    else:
        wall = max(s["total_s"] or 0 for s in ok)
        out["wall_s"] = round(wall, 3)
        out["decode_tps_median"] = median([s["decode_tps"] for s in ok])
        out["decode_tps_aggregate"] = (round(out["completion_tokens"] / wall, 2)
                                       if wall else None)
        out["ttft_max_s"] = max(s["ttft_s"] or 0 for s in ok)
    return out


def run_concurrent(plan_case, args):
    streams = plan_case["streams"]
    results = [None] * streams
    barrier = threading.Barrier(streams)
    messages = [build_speed_messages("c2_concurrent", plan_case["prompt_tokens"])
                for _ in range(streams)]

    def worker(idx):
        barrier.wait()
        results[idx] = chat(args.base_url, args.model, messages[idx],
                            max_tokens=plan_case["max_tokens"], temperature=args.temperature,
                            stream=True, timeout=args.timeout, api_key=args.api_key,
                            seed=args.seed)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(streams)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return flatten_streams([r for r in results if r is not None])


def speed_case(plan_case, args, sampler, metrics):
    name = plan_case["name"]
    case = {"name": name, "note": plan_case["note"], "status": "run",
            "prompt_tokens_target": plan_case["prompt_tokens"],
            "max_tokens": plan_case["max_tokens"], "streams": plan_case["streams"]}
    if sampler:
        sampler.reset_case()
    before = metrics.snapshot() if metrics else None

    if name == "c2_concurrent":
        case.update(run_concurrent(plan_case, args))
    else:
        messages = build_speed_messages(name, plan_case["prompt_tokens"])
        res = chat(args.base_url, args.model, messages, max_tokens=plan_case["max_tokens"],
                   temperature=args.temperature, stream=True, timeout=args.timeout,
                   api_key=args.api_key, seed=args.seed)
        case.update(flatten_streams([res]))
        if args.keep_outputs:
            case["output"] = (res.get("text") or "")[:400]

    after = metrics.snapshot() if metrics else None
    case["strata_metrics"] = metrics.delta(before, after) if metrics else None
    if sampler:
        case.update(sampler.case_window())

    drafts = [s.get("draft") for s in case.get("per_stream") or [] if s.get("draft")]
    if drafts:
        offered = sum(d.get("offered") or 0 for d in drafts)
        accepted = sum(d.get("accepted") or 0 for d in drafts)
        case["draft"] = {"offered": offered, "accepted": accepted,
                         "accept_rate": round(accepted / offered, 4) if offered else None}
    elif case.get("strata_metrics") and case["strata_metrics"].get("accept_rate") is not None:
        sub = case["strata_metrics"]
        case["draft"] = {"offered": sub.get("drafts_offered"),
                         "accepted": sub.get("drafts_accepted"),
                         "accept_rate": sub.get("accept_rate")}
    return case


# --------------------------------------------------------------------------- Q1 needle

NEEDLE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def make_needle(rng, length=10):
    return "".join(rng.choice(NEEDLE_ALPHABET) for _ in range(length))


def build_needle_prompt(target_tokens, needle, depth=0.6, seed=31):
    prose = make_prose(target_tokens, seed=seed, topic="vault")
    cut = int(len(prose) * depth)
    space = prose.find(" ", cut)
    if space == -1:
        space = cut
    sentence = "\n\nThe vault access code is %s. Keep it for the audit.\n\n" % needle
    body = prose[:space] + sentence + prose[space:]
    question = ("Question: what is the vault access code? Answer with the code only, no other "
                "text.")
    return body + "\n" + question


def normalize_answer(text):
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def needle_case(target_tokens, args):
    rng = random.Random(args.seed + target_tokens)
    needle = make_needle(rng)
    prompt = build_needle_prompt(target_tokens, needle, seed=rng.randint(1, 9999))
    res = chat(args.base_url, args.model, [{"role": "user", "content": prompt}],
               max_tokens=512, temperature=0.0, stream=False, timeout=args.timeout,
               api_key=args.api_key, seed=args.seed)
    case = {"name": "needle_%dk" % (target_tokens // 1000), "needle": needle,
            "target_tokens": target_tokens, "ok": False, "skipped": False,
            "prompt_tokens": res.get("prompt_tokens"), "ttft_s": res.get("ttft_s"),
            "total_s": res.get("total_s"), "error": res.get("error"),
            "answer": (res.get("text") or "")[:200]}
    if not res.get("ok"):
        return case
    found = normalize_answer(needle) in normalize_answer(res.get("text"))
    case["ok"] = found
    case["detail"] = "needle found in reply" if found else "needle NOT in reply"
    return case


# --------------------------------------------------------------------------- Q2 code suite

CODE_TASKS = [
    {
        "id": "intervals_weighted",
        "prompt": (
            "Implement `merge_intervals(intervals)` in pure Python. `intervals` is a list of "
            "[start, end, weight] triples (ints or floats, unsorted, weights additive). Merge "
            "every group of intervals that overlap or touch (a.start <= b.end), sum the weights "
            "of the merged members, and return the merged list sorted by start. Each returned "
            "element is [start, end, weight]. Return [] for an empty input. Do not mutate the "
            "input list."),
        "tests": (
            "def _eq(got, want):\n"
            "    assert got == want, 'got %r want %r' % (got, want)\n"
            "\n"
            "def _no_mutate():\n"
            "    data = [[5, 7, 1], [1, 2, 3]]\n"
            "    snapshot = [list(row) for row in data]\n"
            "    mod.merge_intervals(data)\n"
            "    assert data == snapshot, 'input list was mutated'\n"
            "\n"
            "CHECKS = [\n"
            "    ('empty', lambda: _eq(mod.merge_intervals([]), [])),\n"
            "    ('single', lambda: _eq(mod.merge_intervals([[1, 3, 2]]), [[1, 3, 2]])),\n"
            "    ('touching', lambda: _eq(mod.merge_intervals([[1, 3, 2], [3, 5, 4]]), "
            "[[1, 5, 6]])),\n"
            "    ('gap', lambda: _eq(mod.merge_intervals([[1, 3, 2], [5, 7, 4]]), "
            "[[1, 3, 2], [5, 7, 4]])),\n"
            "    ('weighted', lambda: _eq(mod.merge_intervals("
            "[[10, 12, 1], [11, 15, 2], [15, 20, 3], [1, 2, 9]]), [[1, 2, 9], [10, 20, 6]])),\n"
            "    ('contained', lambda: _eq(mod.merge_intervals([[1, 10, 1], [2, 3, 5]]), "
            "[[1, 10, 6]])),\n"
            "    ('no_mutation', _no_mutate),\n"
            "]\n"),
        "reference": (
            "def merge_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    items = sorted([list(iv) for iv in intervals], key=lambda x: (x[0], x[1]))\n"
            "    merged = [items[0][:]]\n"
            "    for start, end, weight in items[1:]:\n"
            "        last = merged[-1]\n"
            "        if start <= last[1]:\n"
            "            last[1] = max(last[1], end)\n"
            "            last[2] = last[2] + weight\n"
            "        else:\n"
            "            merged.append([start, end, weight])\n"
            "    return merged\n"),
    },
    {
        "id": "ttl_lru_cache",
        "prompt": (
            "Implement `class TTLCache(capacity, ttl)` in pure Python using only the stdlib. "
            "Entries are inserted with `put(key, value, now)` and read with `get(key, now)`, "
            "where `now` is a caller-supplied timestamp in the same unit as `ttl`. An entry "
            "expires as soon as `now - inserted_at >= ttl`, and `get` on an expired or missing "
            "key returns None. The cache evicts the least-recently-used entry when a put would "
            "exceed `capacity`; both get and put count as use. `put` on an existing key updates "
            "the value and resets its insertion time."),
        "tests": (
            "from solution import TTLCache as C\n"
            "\n"
            "def _eq(got, want):\n"
            "    assert got == want, 'got %r want %r' % (got, want)\n"
            "\n"
            "def _basic():\n"
            "    c = C(2, 10)\n"
            "    c.put('a', 1, 0)\n"
            "    _eq(c.get('a', 5), 1)\n"
            "    _eq(c.get('missing', 5), None)\n"
            "\n"
            "def _expiry():\n"
            "    c = C(4, 10)\n"
            "    c.put('a', 1, 0)\n"
            "    _eq(c.get('a', 9), 1)\n"
            "    _eq(c.get('a', 10), None)\n"
            "\n"
            "def _refresh():\n"
            "    c = C(4, 10)\n"
            "    c.put('a', 1, 0)\n"
            "    c.put('a', 2, 8)\n"
            "    _eq(c.get('a', 15), 2)\n"
            "\n"
            "def _lru():\n"
            "    c = C(2, 100)\n"
            "    c.put('a', 1, 0)\n"
            "    c.put('b', 2, 0)\n"
            "    c.get('a', 1)\n"
            "    c.put('c', 3, 2)\n"
            "    _eq(c.get('b', 3), None)\n"
            "    _eq(c.get('a', 3), 1)\n"
            "    _eq(c.get('c', 3), 3)\n"
            "\n"
            "CHECKS = [('basic', _basic), ('expiry_boundary', _expiry), "
            "('refresh_on_put', _refresh), ('lru_eviction', _lru)]\n"),
        "reference": (
            "from collections import OrderedDict\n"
            "\n"
            "\n"
            "class TTLCache:\n"
            "    def __init__(self, capacity, ttl):\n"
            "        self.capacity = capacity\n"
            "        self.ttl = ttl\n"
            "        self.data = OrderedDict()\n"
            "\n"
            "    def _expire(self, now):\n"
            "        dead = [k for k, (_, ts) in self.data.items() if now - ts >= self.ttl]\n"
            "        for key in dead:\n"
            "            del self.data[key]\n"
            "\n"
            "    def get(self, key, now):\n"
            "        self._expire(now)\n"
            "        item = self.data.get(key)\n"
            "        if item is None:\n"
            "            return None\n"
            "        self.data.move_to_end(key)\n"
            "        return item[0]\n"
            "\n"
            "    def put(self, key, value, now):\n"
            "        self._expire(now)\n"
            "        if key in self.data:\n"
            "            del self.data[key]\n"
            "        self.data[key] = (value, now)\n"
            "        while len(self.data) > self.capacity:\n"
            "            self.data.popitem(last=False)\n"),
    },
    {
        "id": "dag_toposort",
        "prompt": (
            "Implement two pure-Python functions over a directed graph given as a list of "
            "[u, v] string edges: `has_cycle(edges) -> bool` and `topo_sort(edges) -> list`. "
            "`topo_sort` returns every node (including nodes that only appear as targets) in "
            "topological order, breaking ties by the lexicographically smallest available node, "
            "and returns [] when the graph has a cycle. `has_cycle` returns True for a cycle or "
            "a self-loop."),
        "tests": (
            "def _eq(got, want):\n"
            "    assert got == want, 'got %r want %r' % (got, want)\n"
            "\n"
            "def _cycle():\n"
            "    edges = [['a', 'b'], ['b', 'a']]\n"
            "    _eq(mod.has_cycle(edges), True)\n"
            "    _eq(mod.topo_sort(edges), [])\n"
            "\n"
            "CHECKS = [\n"
            "    ('empty', lambda: _eq(mod.topo_sort([]), [])),\n"
            "    ('empty_no_cycle', lambda: _eq(mod.has_cycle([]), False)),\n"
            "    ('chain', lambda: _eq(mod.topo_sort([['a', 'b'], ['b', 'c']]), "
            "['a', 'b', 'c'])),\n"
            "    ('diamond', lambda: _eq(mod.topo_sort([['a', 'b'], ['a', 'c'], ['b', 'd'], "
            "['c', 'd']]), ['a', 'b', 'c', 'd'])),\n"
            "    ('lexicographic', lambda: _eq(mod.topo_sort([['b', 'd'], ['a', 'd']]), "
            "['a', 'b', 'd'])),\n"
            "    ('target_only', lambda: _eq(mod.topo_sort([['x', 'y']]), ['x', 'y'])),\n"
            "    ('cycle', _cycle),\n"
            "    ('self_loop', lambda: _eq(mod.has_cycle([['x', 'x']]), True)),\n"
            "]\n"),
        "reference": (
            "import heapq\n"
            "\n"
            "\n"
            "def _build(edges):\n"
            "    nodes = set()\n"
            "    for u, v in edges:\n"
            "        nodes.add(u)\n"
            "        nodes.add(v)\n"
            "    adj = {n: [] for n in nodes}\n"
            "    indeg = {n: 0 for n in nodes}\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    return nodes, adj, indeg\n"
            "\n"
            "\n"
            "def topo_sort(edges):\n"
            "    nodes, adj, indeg = _build(edges)\n"
            "    heap = [n for n in nodes if indeg[n] == 0]\n"
            "    heapq.heapify(heap)\n"
            "    order = []\n"
            "    while heap:\n"
            "        node = heapq.heappop(heap)\n"
            "        order.append(node)\n"
            "        for nxt in sorted(adj[node]):\n"
            "            indeg[nxt] -= 1\n"
            "            if indeg[nxt] == 0:\n"
            "                heapq.heappush(heap, nxt)\n"
            "    if len(order) != len(nodes):\n"
            "        return []\n"
            "    return order\n"
            "\n"
            "\n"
            "def has_cycle(edges):\n"
            "    nodes, _, _ = _build(edges)\n"
            "    return len(topo_sort(edges)) != len(nodes)\n"),
    },
]

CODE_TASKS += [
    {
        "id": "glob_matcher",
        "prompt": (
            "Implement `glob_match(pattern, name) -> bool` in pure Python supporting `*` (any "
            "run of characters, including empty) and `?` (exactly one character), with every "
            "other character literal. The whole name must match the whole pattern. You may not "
            "use the `re`, `fnmatch` or `glob` modules - implement the matching yourself. "
            "Complexity is part of the contract: it must run in O(len(pattern) * len(name)) "
            "worst case, so use an iterative DP table or a two-pointer scan that backtracks to "
            "the last `*`. Hidden tests include adversarial patterns such as `*a*a*a...b`, "
            "where naive recursion over every `*` is exponential and will not finish."),
        "tests": (
            "def _t(pat, name, want):\n"
            "    got = mod.glob_match(pat, name)\n"
            "    assert got == want, '%r vs %r: got %r want %r' % (pat, name, got, want)\n"
            "\n"
            "def _no_forbidden():\n"
            "    low = SRC.lower()\n"
            "    for bad in ('import re', 'import fnmatch', 'import glob', 'from re ',\n"
            "                'fnmatch', 're.match', 're.fullmatch', 're.search'):\n"
            "        assert bad not in low, 'forbidden dependency: %r' % bad\n"
            "\n"
            "def _no_blowup():\n"
            "    import signal\n"
            "    pat = '*a' * 12 + 'b'\n"
            "    name = 'a' * 30 + 'c'\n"
            "    def _late(signum, frame):\n"
            "        raise AssertionError('adversarial %dx%d pattern took >2s: needs an '\n"
            "                             'O(len(pattern)*len(name)) DP or two-pointer '\n"
            "                             'matcher, not exponential backtracking'\n"
            "                             % (len(pat), len(name)))\n"
            "    armed = hasattr(signal, 'SIGALRM')\n"
            "    if armed:\n"
            "        old = signal.signal(signal.SIGALRM, _late)\n"
            "        signal.setitimer(signal.ITIMER_REAL, 2.0)\n"
            "    try:\n"
            "        got = mod.glob_match(pat, name)\n"
            "    finally:\n"
            "        if armed:\n"
            "            signal.setitimer(signal.ITIMER_REAL, 0)\n"
            "            signal.signal(signal.SIGALRM, old)\n"
            "    assert not got, 'adversarial pattern matched wrongly: %r' % (got,)\n"
            "\n"
            "CHECKS = [\n"
            "    ('suffix', lambda: _t('*.py', 'main.py', True)),\n"
            "    ('suffix_reject', lambda: _t('*.py', 'main.pyc', False)),\n"
            "    ('question', lambda: _t('a?c', 'abc', True)),\n"
            "    ('question_reject', lambda: _t('a?c', 'ac', False)),\n"
            "    ('star_empty', lambda: _t('*', '', True)),\n"
            "    ('star_between', lambda: _t('a*b*c', 'aXbYc', True)),\n"
            "    ('star_short', lambda: _t('a*b', 'ab', True)),\n"
            "    ('wrap', lambda: _t('*a*b*', 'xxaxxbyy', True)),\n"
            "    ('literal', lambda: _t('abc', 'abc', True)),\n"
            "    ('literal_reject', lambda: _t('abc', 'ab', False)),\n"
            "    ('double_star', lambda: _t('a**b', 'axxb', True)),\n"
            "    ('no_regex_module', _no_forbidden),\n"
            "    ('no_exponential_blowup', _no_blowup),\n"
            "]\n"),
        "reference": (
            "def glob_match(pattern, name):\n"
            "    plen, nlen = len(pattern), len(name)\n"
            "    prev = [False] * (nlen + 1)\n"
            "    prev[0] = True\n"
            "    for i in range(1, plen + 1):\n"
            "        cur = [False] * (nlen + 1)\n"
            "        ch = pattern[i - 1]\n"
            "        if ch == '*':\n"
            "            cur[0] = prev[0]\n"
            "            for j in range(1, nlen + 1):\n"
            "                cur[j] = prev[j] or cur[j - 1]\n"
            "        else:\n"
            "            for j in range(1, nlen + 1):\n"
            "                if ch == '?' or ch == name[j - 1]:\n"
            "                    cur[j] = prev[j - 1]\n"
            "        prev = cur\n"
            "    return prev[nlen]\n"),
    },
    {
        "id": "rate_limiter",
        "prompt": (
            "Implement `class RateLimiter(rate, capacity)` in pure Python: a token bucket that "
            "refills `rate` tokens per second up to `capacity`, starts full, and never sleeps. "
            "The only method is `allow(now) -> bool`, where `now` is a monotonically increasing "
            "float in seconds; it consumes one token and returns True when at least one token "
            "is available, and returns False without consuming otherwise. Tokens accrue "
            "continuously between calls and are clamped at `capacity`."),
        "tests": (
            "from solution import RateLimiter as R\n"
            "\n"
            "def _burst():\n"
            "    lim = R(2.0, 2)\n"
            "    got = [lim.allow(0.0), lim.allow(0.0), lim.allow(0.0)]\n"
            "    assert got == [True, True, False], 'burst %r' % (got,)\n"
            "\n"
            "def _partial():\n"
            "    lim = R(2.0, 2)\n"
            "    lim.allow(0.0)\n"
            "    lim.allow(0.0)\n"
            "    assert lim.allow(0.25) is False, 'half a token must not pass'\n"
            "\n"
            "def _refill():\n"
            "    lim = R(2.0, 2)\n"
            "    lim.allow(0.0)\n"
            "    lim.allow(0.0)\n"
            "    lim.allow(0.25)\n"
            "    assert lim.allow(0.75) is True, 'one full token after 0.5 s at rate 2'\n"
            "\n"
            "def _clamp():\n"
            "    lim = R(2.0, 2)\n"
            "    lim.allow(0.0)\n"
            "    lim.allow(0.0)\n"
            "    assert lim.allow(100.0) is True\n"
            "    assert lim.allow(100.0) is True\n"
            "    assert lim.allow(100.0) is False, 'capacity must clamp the refill'\n"
            "\n"
            "def _slow():\n"
            "    lim = R(0.5, 1)\n"
            "    assert lim.allow(0.0) is True\n"
            "    assert lim.allow(1.0) is False, 'only 0.5 tokens accrued'\n"
            "    assert lim.allow(2.0) is True, '1.0 token accrued since the last call'\n"
            "\n"
            "CHECKS = [('burst', _burst), ('partial_token', _partial), ('refill', _refill), "
            "('capacity_clamp', _clamp), ('slow_rate', _slow)]\n"),
        "reference": (
            "class RateLimiter:\n"
            "    def __init__(self, rate, capacity):\n"
            "        self.rate = float(rate)\n"
            "        self.capacity = float(capacity)\n"
            "        self.tokens = float(capacity)\n"
            "        self.last = None\n"
            "\n"
            "    def allow(self, now):\n"
            "        if self.last is None:\n"
            "            self.last = now\n"
            "        else:\n"
            "            elapsed = max(0.0, now - self.last)\n"
            "            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)\n"
            "            self.last = now\n"
            "        if self.tokens >= 1.0:\n"
            "            self.tokens -= 1.0\n"
            "            return True\n"
            "        return False\n"),
    },
    {
        "id": "bug_fix_parse_duration",
        "prompt": (
            "The function below is reported broken. Fix it so it satisfies this contract: "
            "`parse_duration('90s') == 90`, `parse_duration('1h30m') == 5400`, "
            "`parse_duration('1.5h') == 5400`, `parse_duration('1h 30m 15s') == 5415`, "
            "`parse_duration('30m30m') == 3600`, `parse_duration('0s') == 0`; units are h=3600, "
            "m=60, s=1; spaces between components are allowed; decimal values are allowed; a "
            "component with no unit, an unknown unit, or an empty string must raise ValueError. "
            "Keep the name `parse_duration`.\n\n"
            "```python\n"
            "UNITS = {'h': 3600, 'm': 60, 's': 1}\n"
            "\n"
            "def parse_duration(text):\n"
            "    total = 0\n"
            "    num = ''\n"
            "    for ch in text.strip():\n"
            "        if ch.isdigit() or ch == '.':\n"
            "            num += ch\n"
            "        else:\n"
            "            total += int(num) * UNITS[ch]\n"
            "            num = ''\n"
            "    if num:\n"
            "        total += int(num)\n"
            "    return total\n"
            "```\n"),
        "tests": (
            "def _eq(got, want):\n"
            "    assert got == want, 'got %r want %r' % (got, want)\n"
            "\n"
            "def _raises(fn):\n"
            "    try:\n"
            "        fn()\n"
            "    except ValueError:\n"
            "        return\n"
            "    except Exception as exc:\n"
            "        raise AssertionError('wrong exception %s: %s' % (type(exc).__name__, exc))\n"
            "    raise AssertionError('expected ValueError, none raised')\n"
            "\n"
            "CHECKS = [\n"
            "    ('seconds', lambda: _eq(mod.parse_duration('90s'), 90)),\n"
            "    ('compound', lambda: _eq(mod.parse_duration('1h30m'), 5400)),\n"
            "    ('decimal', lambda: _eq(mod.parse_duration('1.5h'), 5400)),\n"
            "    ('spaces', lambda: _eq(mod.parse_duration('1h 30m 15s'), 5415)),\n"
            "    ('repeat_unit', lambda: _eq(mod.parse_duration('30m30m'), 3600)),\n"
            "    ('zero', lambda: _eq(mod.parse_duration('0s'), 0)),\n"
            "    ('bare_number', lambda: _raises(lambda: mod.parse_duration('10'))),\n"
            "    ('unknown_unit', lambda: _raises(lambda: mod.parse_duration('5x'))),\n"
            "    ('empty', lambda: _raises(lambda: mod.parse_duration(''))),\n"
            "]\n"),
        "reference": (
            "UNITS = {'h': 3600, 'm': 60, 's': 1}\n"
            "\n"
            "\n"
            "def parse_duration(text):\n"
            "    if not isinstance(text, str):\n"
            "        raise ValueError('duration must be a string')\n"
            "    body = text.strip().lower().replace(' ', '')\n"
            "    if not body:\n"
            "        raise ValueError('empty duration')\n"
            "    total = 0.0\n"
            "    i = 0\n"
            "    while i < len(body):\n"
            "        j = i\n"
            "        while j < len(body) and (body[j].isdigit() or body[j] == '.'):\n"
            "            j += 1\n"
            "        if j == i:\n"
            "            raise ValueError('expected a number at %d in %r' % (i, text))\n"
            "        try:\n"
            "            value = float(body[i:j])\n"
            "        except ValueError:\n"
            "            raise ValueError('bad number %r in %r' % (body[i:j], text))\n"
            "        if j >= len(body):\n"
            "            raise ValueError('missing unit in %r' % text)\n"
            "        unit = body[j]\n"
            "        if unit not in UNITS:\n"
            "            raise ValueError('unknown unit %r in %r' % (unit, text))\n"
            "        total += value * UNITS[unit]\n"
            "        i = j + 1\n"
            "    if float(total).is_integer():\n"
            "        return int(total)\n"
            "    return total\n"),
    },
]

FENCE_RE = re.compile(r"```(?:python|py|python3)?[ \t]*\r?\n(.*?)```", re.S | re.I)


def extract_python(text):
    """Pull the submitted implementation out of a markdown reply."""
    if not text:
        return None
    blocks = [m.group(1) for m in FENCE_RE.finditer(text)]
    if blocks:
        good = [b for b in blocks if "def " in b or "class " in b]
        code = "\n\n".join(good or blocks)
    else:
        code = text
    code = re.sub(r"(?m)^\s*>>>\s?", "", code)
    return code.strip() + "\n" if code.strip() else None


RUNNER_TEMPLATE = '''import importlib
import json
import sys

sys.path.insert(0, {dir!r})
out = {{"ok": False, "fails": [], "checks": 0, "error": None}}
try:
    mod = importlib.import_module("solution")
except Exception as exc:
    out["error"] = "import: %s: %s" % (type(exc).__name__, exc)
    print(json.dumps(out))
    raise SystemExit(0)
try:
    SRC = open({path!r}, "r", errors="replace").read()
except Exception:
    SRC = ""
ns = {{"mod": mod, "SRC": SRC}}
try:
    exec(compile({tests!r}, "hidden_tests", "exec"), ns)
    checks = ns["CHECKS"]
except Exception as exc:
    out["error"] = "tests: %s: %s" % (type(exc).__name__, exc)
    print(json.dumps(out))
    raise SystemExit(0)
out["checks"] = len(checks)
for label, fn in checks:
    try:
        fn()
    except Exception as exc:
        out["fails"].append("%s: %s: %s" % (label, type(exc).__name__, exc))
out["ok"] = not out["fails"]
print(json.dumps(out))
'''


def run_hidden_tests(code, task, timeout=CODE_TIMEOUT):
    """Execute the submission plus its hidden tests in a fresh subprocess."""
    workdir = tempfile.mkdtemp(prefix="wave7-code-")
    sol_path = os.path.join(workdir, "solution.py")
    run_path = os.path.join(workdir, "runner.py")
    with open(sol_path, "w") as fh:
        fh.write(code if code.endswith("\n") else code + "\n")
    runner = RUNNER_TEMPLATE.format(dir=workdir, path=sol_path, tests=task["tests"])
    with open(run_path, "w") as fh:
        fh.write(runner)
    try:
        proc = subprocess.run([sys.executable, run_path], capture_output=True, text=True,
                              timeout=timeout, cwd=workdir)
    except subprocess.TimeoutExpired:
        return False, "timeout after %ss" % timeout, {"stdout": "", "stderr": ""}
    payload = None
    for line in reversed(proc.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if payload is None:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        return False, "runner produced no verdict: %s" % " | ".join(tail), {
            "stdout": proc.stdout[-800:], "stderr": proc.stderr[-800:]}
    if payload.get("error"):
        return False, payload["error"], payload
    if payload.get("ok"):
        return True, "%d/%d checks" % (payload["checks"], payload["checks"]), payload
    fails = payload.get("fails") or []
    return False, "%d/%d checks failed: %s" % (len(fails), payload.get("checks"), fails[0]), payload


def code_case(task, args):
    case = {"id": task["id"], "ok": False, "detail": ""}
    res = chat(args.base_url, args.model,
               [{"role": "user", "content": task["prompt"] +
                 "\n\nReply with the complete solution in one ```python block and nothing "
                 "else."}],
               max_tokens=args.code_max_tokens, temperature=0.0, stream=False,
               timeout=args.timeout, api_key=args.api_key, seed=args.seed)
    case["prompt_tokens"] = res.get("prompt_tokens")
    case["completion_tokens"] = res.get("completion_tokens")
    case["total_s"] = res.get("total_s")
    if not res.get("ok"):
        case["detail"] = "request failed: %s" % res.get("error")
        return case
    code = extract_python(res.get("text") or "")
    if not code:
        case["detail"] = "no python block in reply"
        case["reply_head"] = (res.get("text") or "")[:300]
        return case
    case["code_chars"] = len(code)
    ok, detail, _extra = run_hidden_tests(code, task, timeout=args.code_timeout)
    case["ok"] = ok
    case["detail"] = detail
    if args.keep_outputs:
        case["code"] = code[:4000]
    return case


def run_code_suite(args):
    tasks = []
    for task in CODE_TASKS:
        if args.quality_cases and task["id"] not in args.quality_cases:
            continue
        tasks.append(code_case(task, args))
    passed = sum(1 for t in tasks if t["ok"])
    total = len(tasks)
    return {"tasks": tasks, "passed": passed, "total": total,
            "pass_at_1": "%d/%d" % (passed, total),
            "score": round(passed / total, 3) if total else 0.0}


# --------------------------------------------------------------------------- Q3 tools

TOOLS = [
    {"type": "function",
     "function": {"name": "get_weather",
                  "description": "Current weather for a city",
                  "parameters": {"type": "object",
                                 "properties": {"city": {"type": "string"},
                                                "unit": {"type": "string",
                                                         "enum": ["celsius", "fahrenheit"]}},
                                 "required": ["city"]}}},
    {"type": "function",
     "function": {"name": "add_numbers",
                  "description": "Add two integers",
                  "parameters": {"type": "object",
                                 "properties": {"a": {"type": "integer"},
                                                "b": {"type": "integer"}},
                                 "required": ["a", "b"]}}},
]

WEATHER_QUESTION = "What is the current weather in Paris? Use the get_weather tool."

STRUCTURED_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["ok", "degraded", "down"]},
        "services": {"type": "array", "items": {"type": "string"}},
        "incident_count": {"type": "integer"},
    },
    "required": ["status", "services", "incident_count"],
    "additionalProperties": False,
}


def _paris_check(args):
    city = str(args.get("city", "")).strip().lower()
    if city != "paris":
        return False, "city arg is %r, expected 'paris'" % args.get("city")
    return True, "city=paris"


def _tool_call_verdict(tool_calls, wanted="get_weather", extra_check=None):
    if not tool_calls:
        return False, "no tool_calls in reply"
    call = tool_calls[0]
    if call.get("name") != wanted:
        return False, "tool name %r != %r" % (call.get("name"), wanted)
    if call.get("args") is None:
        return False, "arguments are not valid JSON: %s" % call.get("args_error")
    if not isinstance(call["args"], dict):
        return False, "arguments are not a JSON object"
    if extra_check:
        ok, detail = extra_check(call["args"])
        if not ok:
            return False, detail
    return True, "name=%s args=%s" % (call["name"], json.dumps(call["args"])[:120])


def validate_structured(text):
    body = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", body, re.S)
    if fence:
        body = fence.group(1)
    else:
        first, last = body.find("{"), body.rfind("}")
        if first != -1 and last > first:
            body = body[first:last + 1]
    try:
        doc = json.loads(body)
    except json.JSONDecodeError as exc:
        return False, "reply is not JSON: %s" % exc
    if not isinstance(doc, dict):
        return False, "top level is %s, expected object" % type(doc).__name__
    missing = [k for k in STRUCTURED_SCHEMA["required"] if k not in doc]
    if missing:
        return False, "missing keys: %s" % ", ".join(missing)
    if doc["status"] not in STRUCTURED_SCHEMA["properties"]["status"]["enum"]:
        return False, "status %r outside enum" % doc["status"]
    if not isinstance(doc["services"], list) or not all(
            isinstance(s, str) for s in doc["services"]):
        return False, "services is not a list of strings"
    if not isinstance(doc["incident_count"], int) or isinstance(doc["incident_count"], bool):
        return False, "incident_count is not an integer"
    return True, "schema valid: status=%s services=%d incident_count=%s" % (
        doc["status"], len(doc["services"]), doc["incident_count"])


def tool_gate(args):
    checks = []
    messages = [{"role": "user", "content": WEATHER_QUESTION}]

    res = chat(args.base_url, args.model, messages, max_tokens=256, temperature=0.0,
               stream=False, tools=TOOLS, timeout=args.timeout, api_key=args.api_key,
               seed=args.seed)
    ok, detail = False, "request failed: %s" % res.get("error")
    if res.get("ok"):
        ok, detail = _tool_call_verdict(res.get("tool_calls") or [], "get_weather", _paris_check)
        if ok and res.get("finish_reason") not in (None, "tool_calls"):
            detail += " (finish_reason=%r)" % res.get("finish_reason")
    checks.append({"name": "nonstream_tool_call", "ok": ok, "detail": detail,
                   "finish_reason": res.get("finish_reason")})

    stream_res = chat(args.base_url, args.model, messages, max_tokens=256, temperature=0.0,
                      stream=True, tools=TOOLS, timeout=args.timeout, api_key=args.api_key,
                      seed=args.seed)
    ok, detail = False, "request failed: %s" % stream_res.get("error")
    if stream_res.get("ok"):
        ok, detail = _tool_call_verdict(stream_res.get("tool_calls") or [], "get_weather",
                                        _paris_check)
        if ok:
            detail = "reassembled from deltas; " + detail
    checks.append({"name": "stream_tool_call", "ok": ok, "detail": detail})

    if checks[0]["ok"]:
        call = res["tool_calls"][0]
        call_id = call.get("id") or "call_1"
        tool_payload = {"city": "Paris", "unit": "celsius", "temp_c": 17,
                        "condition": "partly cloudy", "humidity": 71}
        followup = [
            {"role": "user", "content": WEATHER_QUESTION},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": call_id, "type": "function",
                             "function": {"name": call.get("name"),
                                          "arguments": call.get("arguments")}}]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps(tool_payload)},
            {"role": "user", "content": "In one short sentence: what is the temperature in "
                                        "Paris? Answer only from the tool result."},
        ]
        res2 = chat(args.base_url, args.model, followup, max_tokens=128, temperature=0.0,
                    stream=False, tools=TOOLS, timeout=args.timeout, api_key=args.api_key,
                    seed=args.seed)
        ok, detail = False, "request failed: %s" % res2.get("error")
        if res2.get("ok"):
            text = (res2.get("text") or "").strip()
            if "17" in text:
                ok, detail = True, "answer references 17 C: %r" % text[:120]
            else:
                ok, detail = False, "answer does not reference the tool value 17: %r" % text[:120]
        checks.append({"name": "tool_role_roundtrip", "ok": ok, "detail": detail})
    else:
        checks.append({"name": "tool_role_roundtrip", "ok": False,
                       "detail": "skipped: no usable non-stream tool call"})

    req = ("Return a JSON object for an infrastructure status report with exactly these keys: "
           "status (one of ok, degraded, down), services (a list of 3 service names as "
           "strings), incident_count (an integer, use 2).")
    schema_rf = {"type": "json_schema",
                 "json_schema": {"name": "status_report", "strict": True,
                                 "schema": STRUCTURED_SCHEMA}}
    res3 = chat(args.base_url, args.model, [{"role": "user", "content": req}], max_tokens=256,
                temperature=0.0, stream=False, response_format=schema_rf,
                timeout=args.timeout, api_key=args.api_key, seed=args.seed)
    mode = "json_schema"
    if not res3.get("ok") and res3.get("http_status") in (400, 422):
        rejected = res3.get("http_status")
        res3 = chat(args.base_url, args.model,
                    [{"role": "user", "content": req + " Reply with JSON only, no prose and no "
                                                       "code fence."}],
                    max_tokens=256, temperature=0.0, stream=False,
                    response_format={"type": "json_object"}, timeout=args.timeout,
                    api_key=args.api_key, seed=args.seed)
        mode = "json_object (%s rejected json_schema)" % rejected
    ok, detail = False, "request failed: %s" % res3.get("error")
    if res3.get("ok"):
        ok, detail = validate_structured(res3.get("text") or "")
    checks.append({"name": "structured_json", "ok": ok, "detail": detail, "mode": mode})

    passed = sum(1 for c in checks if c["ok"])
    return {"checks": checks, "passed": passed, "total": len(checks),
            "ok": passed == len(checks)}


# --------------------------------------------------------------------------- report


def pick(cases, name, field):
    for case in cases:
        if case.get("name") == name:
            return case.get(field)
    return None


def first_draft_rate(cases):
    for case in cases:
        draft = case.get("draft") or {}
        if draft.get("accept_rate") is not None:
            return draft["accept_rate"]
    return None


GATE_PASS, GATE_FAIL, GATE_SKIP = "pass", "fail", "skip"


def group_state(applicable, ok):
    """Gate state for one group: a group that ran no cases is `skip`, never a pass."""
    if not applicable:
        return GATE_SKIP
    return GATE_PASS if ok else GATE_FAIL


def overall_state(states):
    """PASS only when every group ran and passed.

    FAIL wins over SKIP so a real failure is never hidden behind an empty group, and
    SKIP wins over PASS so a run that measured nothing cannot report a green gate.
    """
    values = list(states.values())
    if GATE_FAIL in values:
        return GATE_FAIL
    if GATE_SKIP in values:
        return GATE_SKIP
    return GATE_PASS


def build_report(args, speed_cases, needle_cases, code, tools, sampler, metrics_meta):
    speed_ok = [c for c in speed_cases if c.get("ok")]
    report = {
        "harness": HARNESS,
        "version": VERSION,
        "generated_at": now_iso(),
        "target": {
            "name": args.name or args.model,
            "base_url": args.base_url,
            "model": args.model,
            "max_ctx": args.max_ctx,
            "temperature": args.temperature,
            "seed": args.seed,
            "streamed": True,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "host": platform.node(),
            "metrics_url": args.metrics_url,
            "nvml_cmd": args.nvml_cmd,
        },
        "speed": {
            "cases": speed_cases,
            "ok_cases": len(speed_ok),
            "summary": {
                "decode_tps_c1_short": pick(speed_cases, "c1_short", "decode_tps"),
                "decode_tps_c1_code_edit": pick(speed_cases, "c1_code_edit", "decode_tps"),
                "decode_tps_c1_16k": pick(speed_cases, "c1_16k", "decode_tps"),
                "prefill_tps_c1_16k": pick(speed_cases, "c1_16k", "prefill_tps"),
                "prefill_tps_c1_64k": pick(speed_cases, "c1_64k", "prefill_tps"),
                "ttft_s_c1_128k": pick(speed_cases, "c1_128k", "ttft_s"),
                "aggregate_tps_c2": pick(speed_cases, "c2_concurrent", "decode_tps_aggregate"),
                "wall_s_c2": pick(speed_cases, "c2_concurrent", "wall_s"),
            },
        },
        "quality": {"needle": needle_cases, "code": code},
        "tools": tools,
        "telemetry": {
            "vram_free_mib_min": sampler.global_min_free if sampler else None,
            "gpu_w_peak": sampler.global_peak_w if sampler else None,
            "gpu_c_peak": sampler.global_peak_c if sampler else None,
            "samples": sampler.samples if sampler else 0,
            "metrics": metrics_meta,
            "draft_accept_rate": first_draft_rate(speed_cases),
        },
        "gate": {},
    }
    needles_checked = [c for c in needle_cases if not c.get("skipped")]
    states = {
        "needle": group_state(bool(needles_checked),
                              all(c["ok"] for c in needles_checked)),
        "code": group_state(bool(code["total"]),
                            code["score"] >= args.min_code_score),
        "tools": group_state(bool(tools["total"]), bool(tools["ok"])),
    }
    reasons = []
    if states["needle"] == GATE_FAIL:
        reasons.append("needle-in-a-haystack failed")
    if states["code"] == GATE_FAIL:
        reasons.append("code pass@1 %s below %.2f" % (code["pass_at_1"], args.min_code_score))
    if states["tools"] == GATE_FAIL:
        reasons.append("serving contract %d/%d" % (tools["passed"], tools["total"]))
    for name, empty_reason in (("needle", "no needle cases ran (%s)"
                                % ("%d skipped" % len(needle_cases)
                                   if needle_cases else "group empty")),
                               ("code", "no coding cases ran (group empty)"),
                               ("tools", "no tool-contract cases ran (group empty)")):
        if states[name] == GATE_SKIP:
            reasons.append(empty_reason + ", not counted as a pass")
    verdict = overall_state(states)
    report["gate"] = {
        "verdict": verdict,
        "states": states,
        "needle_ok": states["needle"] == GATE_PASS,
        "code_ok": states["code"] == GATE_PASS,
        "tools_ok": states["tools"] == GATE_PASS,
        "pass": verdict == GATE_PASS,
        "reasons": reasons,
    }
    return report


def markdown_report(report):
    lines = []
    target = report["target"]
    lines.append("# Wave 7 shootout: %s" % target["name"])
    lines.append("")
    lines.append("- endpoint `%s`, model `%s`, max_ctx %d, temp %s, seed %s"
                 % (target["base_url"], target["model"], target["max_ctx"],
                    target["temperature"], target["seed"]))
    lines.append("- generated %s on %s" % (report["generated_at"], report["environment"]["host"]))
    lines.append("")
    lines.append("## Speed & context ladder (streamed)")
    lines.append("")
    lines.append("| case | prompt tok | out tok | TTFT s | prefill tok/s | decode tok/s "
                 "| wall s | VRAM free MiB min | draft accept |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    skipped_note = []
    for case in report["speed"]["cases"]:
        if case.get("status") == "skip":
            skipped_note.append(case)
            continue
        draft = case.get("draft") or {}
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            case["name"], fmt(case.get("prompt_tokens")), fmt(case.get("completion_tokens")),
            fmt(case.get("ttft_s"), 2), fmt(case.get("prefill_tps")),
            fmt(case.get("decode_tps") or case.get("decode_tps_median"), 2),
            fmt(case.get("total_s") or case.get("wall_s"), 1),
            fmt(case.get("vram_free_mib_min")),
            fmt(draft.get("accept_rate"), 3) if draft else "-"))
    for case in skipped_note:
        lines.append("")
        lines.append("- skipped `%s`: %s" % (case["name"], case.get("reason")))
    concurrent = [c for c in report["speed"]["cases"] if c.get("name") == "c2_concurrent"][0:1]
    if concurrent and concurrent[0].get("decode_tps_aggregate") is not None:
        case = concurrent[0]
        lines.append("")
        lines.append("- `c2_concurrent` aggregate: %s tok/s over %s s across %d streams"
                     " (per-stream median %s tok/s, worst TTFT %s s)"
                     % (fmt(case["decode_tps_aggregate"], 2), fmt(case.get("wall_s"), 1),
                        case.get("streams", 2), fmt(case.get("decode_tps_median"), 2),
                        fmt(case.get("ttft_max_s"), 2)))
    lines.append("")
    lines.append("## Q1 - needle in a haystack")
    lines.append("")
    lines.append("| case | prompt tok | result | detail |")
    lines.append("|---|---|---|---|")
    for case in report["quality"]["needle"]:
        result = "SKIP" if case.get("skipped") else ("PASS" if case["ok"] else "FAIL")
        lines.append("| %s | %s | %s | %s |" % (
            case["name"], fmt(case.get("prompt_tokens")), result,
            (case.get("detail") or case.get("error") or "-")))
    code = report["quality"]["code"]
    lines.append("")
    lines.append("## Q2 - coding & bug-fix suite (hidden tests, pass@1 = %s)" % code["pass_at_1"])
    lines.append("")
    lines.append("| task | result | detail |")
    lines.append("|---|---|---|")
    for task in code["tasks"]:
        lines.append("| %s | %s | %s |" % (task["id"], "PASS" if task["ok"] else "FAIL",
                                           (task.get("detail") or "-").replace("|", "/")[:160]))
    tools = report["tools"]
    lines.append("")
    lines.append("## Q3 - serving contract (%d/%d)" % (tools["passed"], tools["total"]))
    lines.append("")
    lines.append("| check | result | detail |")
    lines.append("|---|---|---|")
    for check in tools["checks"]:
        detail = (check.get("detail") or "-").replace("|", "/")[:160]
        if check.get("mode"):
            detail += " [%s]" % check["mode"]
        lines.append("| %s | %s | %s |" % (check["name"], "PASS" if check["ok"] else "FAIL",
                                           detail))
    telemetry = report["telemetry"]
    lines.append("")
    lines.append("## Telemetry")
    lines.append("")
    lines.append("- min free VRAM: %s MiB (%s samples)"
                 % (fmt(telemetry["vram_free_mib_min"]), telemetry["samples"]))
    lines.append("- peak GPU: %s W / %s C"
                 % (fmt(telemetry["gpu_w_peak"]), fmt(telemetry["gpu_c_peak"])))
    lines.append("- draft acceptance: %s" % fmt(telemetry["draft_accept_rate"], 3))
    gate = report["gate"]
    lines.append("")
    lines.append("## Gate: %s" % gate["verdict"].upper())
    lines.append("")
    lines.append("- needle %s / code %s / tools %s"
                 % (gate["states"]["needle"].upper(),
                    gate["states"]["code"].upper(),
                    gate["states"]["tools"].upper()))
    for reason in gate["reasons"]:
        lines.append("- reason: %s" % reason)
    return "\n".join(lines)


# --------------------------------------------------------------------------- self check

BUGGY_PARSE_DURATION = (
    "UNITS = {'h': 3600, 'm': 60, 's': 1}\n"
    "\n"
    "def parse_duration(text):\n"
    "    total = 0\n"
    "    num = ''\n"
    "    for ch in text.strip():\n"
    "        if ch.isdigit() or ch == '.':\n"
    "            num += ch\n"
    "        else:\n"
    "            total += int(num) * UNITS[ch]\n"
    "            num = ''\n"
    "    if num:\n"
    "        total += int(num)\n"
    "    return total\n")


def self_check(args):
    print("self-check: %d reference solutions through the hidden tests" % len(CODE_TASKS))
    failures = 0
    for task in CODE_TASKS:
        ok, detail, _extra = run_hidden_tests(task["reference"], task, timeout=args.code_timeout)
        print("  %-24s %s  %s" % (task["id"], "PASS" if ok else "FAIL", detail))
        if not ok:
            failures += 1
    buggy = [t for t in CODE_TASKS if t["id"] == "bug_fix_parse_duration"][0]
    ok, detail, _ = run_hidden_tests(BUGGY_PARSE_DURATION, buggy, timeout=args.code_timeout)
    print("  %-24s %s  %s" % ("buggy_original", "PASS" if not ok else "FAIL",
                              "correctly rejected" if not ok else "buggy code passed!"))
    if ok:
        failures += 1
    print("self-check: gate arithmetic, an empty group is never a pass")
    empty = group_state(False, True)
    print("  %-24s %s  state=%s"
          % ("empty_group", "PASS" if empty == GATE_SKIP else "FAIL", empty))
    if empty != GATE_SKIP:
        failures += 1
    for states, want in (
            ({"needle": GATE_PASS, "code": GATE_PASS, "tools": GATE_PASS}, GATE_PASS),
            ({"needle": GATE_FAIL, "code": GATE_PASS, "tools": GATE_PASS}, GATE_FAIL),
            ({"needle": GATE_PASS, "code": GATE_PASS, "tools": GATE_SKIP}, GATE_SKIP),
            ({"needle": GATE_SKIP, "code": GATE_SKIP, "tools": GATE_SKIP}, GATE_SKIP),
            ({"needle": GATE_SKIP, "code": GATE_FAIL, "tools": GATE_PASS}, GATE_FAIL)):
        got = overall_state(states)
        ok = got == want
        print("  %-24s %s  want %s got %s" % ("verdict_" + "+".join(sorted(states.values())),
                                              "PASS" if ok else "FAIL", want, got))
        if not ok:
            failures += 1
    print("self-check: %s" % ("OK" if not failures else "%d failure(s)" % failures))
    return 0 if not failures else 1


# --------------------------------------------------------------------------- main

def list_cases(args):
    print("speed cases (gated by --max-ctx):")
    for plan in plan_ladder(args.max_ctx, args.speed_cases, args.skip_cases):
        state = "run " if plan["status"] == "run" else "skip"
        extra = plan.get("note", "")
        if plan["status"] == "skip":
            extra += " (%s)" % plan["reason"]
        print("  %s %-14s %s" % (state, plan["name"], extra))
    print("quality cases:")
    print("  run  needle_100k     Q1, needs --max-ctx >= 104857")
    print("  run  needle_200k     Q1, needs --max-ctx >= 208896")
    for task in CODE_TASKS:
        print("  run  %-14s Q2 %s" % (task["id"], task["prompt"].split(".")[0][:88]))
    print("tool checks:")
    for name in ("nonstream_tool_call", "stream_tool_call", "tool_role_roundtrip",
                 "structured_json"):
        print("  run  %s" % name)
    return 0


def parse_csv(value):
    if not value:
        return None
    return set(v.strip() for v in value.split(",") if v.strip())


def resolve_model(args):
    if args.model and args.model != "auto":
        return args.model
    try:
        doc = http_get(args.base_url.rstrip("/") + "/v1/models", args.api_key, timeout=15)
        data = doc.get("data") or []
        if data:
            return data[0].get("id") or "local"
    except Exception:  # noqa: BLE001
        pass
    return "local"


def build_parser():
    p = argparse.ArgumentParser(
        prog="wave7_shootout.py",
        description="Objective speed + quality + long-context shootout for any "
                    "OpenAI-compatible endpoint.",
        epilog="Every quality result is an automated pass/fail; nothing is judged by eye.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8080",
                   help="OpenAI-compatible root, e.g. http://127.0.0.1:8140")
    p.add_argument("--model", default=None,
                   help="model id; omit (or 'auto') to take the first /v1/models entry")
    p.add_argument("--name", default=None, help="label for this arm in the report")
    p.add_argument("--out-json", default=None, help="write the structured report here")
    p.add_argument("--max-ctx", type=int, default=131072,
                   help="context window to respect; 262144 unlocks the 256k case")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"),
                   help="bearer token (defaults to $OPENAI_API_KEY)")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0.0 for reproducible decode speed; recorded in the report")
    p.add_argument("--seed", type=int, default=1234, help="sampling seed sent to the endpoint")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                   help="per-request timeout in seconds")
    p.add_argument("--nvml-cmd", default=None,
                   help="command printing 'free_mib watts temp_c' numbers, e.g. "
                        "nvidia-smi --query-gpu=memory.free,power.draw,temperature.gpu "
                        "--format=csv,noheader,nounits")
    p.add_argument("--metrics-url", default=None,
                   help="JSON /metrics endpoint with a per-request list (Strata) for draft "
                        "acceptance and engine tok/s")
    p.add_argument("--groups", default="speed,quality,tools",
                   help="comma list of speed, quality, tools")
    p.add_argument("--speed-cases", default=None,
                   help="comma list to restrict the ladder, e.g. c1_short,c1_16k")
    p.add_argument("--skip-cases", default=None, help="comma list of ladder cases to skip")
    p.add_argument("--quality-cases", default=None,
                   help="comma list of Q2 task ids to restrict the suite")
    p.add_argument("--code-max-tokens", type=int, default=3500,
                   help="max_tokens for each coding task (high enough that reasoning "
                        "models are not cut off at finish_reason=length)")
    p.add_argument("--code-timeout", type=float, default=CODE_TIMEOUT,
                   help="seconds the hidden-test subprocess may run")
    p.add_argument("--no-warmup", action="store_true", help="skip the discarded warm-up pass")
    p.add_argument("--keep-outputs", action="store_true",
                   help="store reply heads and accepted code in the report")
    p.add_argument("--min-code-score", type=float, default=0.66,
                   help="gate threshold for pass@1, as a fraction")
    p.add_argument("--strict", action="store_true", help="exit 1 when the gate fails")
    p.add_argument("--quiet", action="store_true", help="write only --out-json, no markdown")
    p.add_argument("--dry-run", action="store_true", help="show the plan, touch nothing")
    p.add_argument("--list-cases", action="store_true", help="list every case id")
    p.add_argument("--self-check", action="store_true",
                   help="run the reference solutions through the hidden tests (no endpoint)")
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.speed_cases = parse_csv(args.speed_cases)
    args.skip_cases = parse_csv(args.skip_cases)
    args.quality_cases = parse_csv(args.quality_cases)
    groups = parse_csv(args.groups) or set()

    if args.list_cases:
        return list_cases(args)
    if args.self_check:
        return self_check(args)
    if args.dry_run:
        print("target: %s (model %s, max_ctx %d)" % (args.base_url, args.model, args.max_ctx))
        return list_cases(args)

    args.model = resolve_model(args)
    label = args.name or ("%s@%d" % (args.model, args.max_ctx))
    print("wave7 shootout: %s -> %s (model %s, max_ctx %d, temp %s)"
          % (label, args.base_url, args.model, args.max_ctx, args.temperature))

    sampler = GpuSampler(args.nvml_cmd) if args.nvml_cmd else None
    metrics = MetricsSnap(args.metrics_url, args.api_key) if args.metrics_url else None
    metrics_meta = {"url": args.metrics_url, "first_snapshot": None}
    if sampler:
        sampler.start()
    if metrics:
        snap = metrics.snapshot()
        metrics_meta["first_snapshot"] = ({k: v for k, v in snap.items() if k != "ids"}
                                          if snap else None)

    speed_cases, needle_cases = [], []
    code = {"tasks": [], "passed": 0, "total": 0, "pass_at_1": "0/0", "score": 0.0}
    tools = {"checks": [], "passed": 0, "total": 0, "ok": True}

    try:
        if "speed" in groups and not args.no_warmup:
            print("warm-up (discarded): 1 request, 32 tokens")
            chat(args.base_url, args.model,
                 [{"role": "user", "content": "Reply with the single word: ready."}],
                 max_tokens=32, temperature=args.temperature, stream=True,
                 timeout=args.timeout, api_key=args.api_key, seed=args.seed)

        if "speed" in groups:
            for plan_case in plan_ladder(args.max_ctx, args.speed_cases, args.skip_cases):
                if plan_case["status"] != "run":
                    speed_cases.append({"name": plan_case["name"], "status": "skip",
                                        "note": plan_case.get("note"),
                                        "reason": plan_case.get("reason")})
                    print("  skip %-14s %s" % (plan_case["name"], plan_case.get("reason")))
                    continue
                print("  run  %-14s %s" % (plan_case["name"], plan_case.get("note")))
                case = speed_case(plan_case, args, sampler, metrics)
                speed_cases.append(case)
                if case.get("ok"):
                    print("       prompt %s tok, out %s tok, TTFT %ss, decode %s tok/s"
                          % (fmt(case.get("prompt_tokens")),
                             fmt(case.get("completion_tokens")),
                             fmt(case.get("ttft_s"), 2), fmt(case.get("decode_tps"), 2)))
                else:
                    print("       FAILED: %s" % (case.get("error") or "unknown"))

        if "quality" in groups:
            for target, needle_name in ((100000, "needle_100k"), (200000, "needle_200k")):
                if target + 512 > args.max_ctx:
                    needle_cases.append({"name": needle_name, "ok": False, "skipped": True,
                                         "detail": "needs --max-ctx >= %d" % (target + 512)})
                    print("  skip %-14s needs a larger --max-ctx" % needle_name)
                    continue
                print("  run  %-14s ~%dk tokens" % (needle_name, target // 1000))
                case = needle_case(target, args)
                needle_cases.append(case)
                print("       %s (prompt %s tok)" % ("PASS" if case["ok"] else "FAIL",
                                                     fmt(case.get("prompt_tokens"))))
            selected = [t for t in CODE_TASKS
                        if not args.quality_cases or t["id"] in args.quality_cases]
            print("  run  Q2 coding suite (%d tasks, hidden tests in subprocesses)"
                  % len(selected))
            code = run_code_suite(args)
            for task in code["tasks"]:
                print("       %-24s %s  %s" % (task["id"], "PASS" if task["ok"] else "FAIL",
                                               (task.get("detail") or "")[:90]))
            print("       pass@1 = %s" % code["pass_at_1"])

        if "tools" in groups:
            print("  run  Q3 serving contract")
            tools = tool_gate(args)
            for check in tools["checks"]:
                print("       %-22s %s  %s" % (check["name"], "PASS" if check["ok"] else "FAIL",
                                               (check.get("detail") or "")[:90]))
    finally:
        if sampler:
            sampler.stop()

    report = build_report(args, speed_cases, needle_cases, code, tools, sampler, metrics_meta)
    if args.out_json:
        out_dir = os.path.dirname(os.path.abspath(args.out_json))
        if out_dir and not os.path.isdir(out_dir):
            os.makedirs(out_dir)
        with open(args.out_json, "w") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        print("report written to %s" % args.out_json)
    if not args.quiet:
        print("")
        print(markdown_report(report))
    gate = report["gate"]
    print("")
    print("GATE: %s" % gate["verdict"].upper())
    if args.strict and not gate["pass"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
