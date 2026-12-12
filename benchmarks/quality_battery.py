#!/usr/bin/env python3
"""quality_battery.py - eight objectively graded tasks against a live OpenAI endpoint.

Every task is scored by executing or comparing against a reference computed here, not by
reading the model's prose:

  1  hard combinatorics (brute-force reference)
  2  python asyncio race diagnosis and fix (fixed module run against hidden tests)
  3  SQL window function with ties and NULLs (executed in sqlite3 against a live database)
  4  nested JSON extraction with exact schema and field assertions
  5  dynamic programming (edit distance with custom costs, hidden tests incl. large input)
  6  logic / constraint deduction (uniqueness proved by brute force here)
  7  code review: report the exact lines of a race and an off-by-one (JSON findings)
  8  agentic tool use: two tools, exact arguments, then synthesise the tool results

usage:
  python3 quality_battery.py --base-url http://127.0.0.1:11434 --model qwen4-gsq-128k \
      --out-json prod_wave7_quality_battery.json
  python3 quality_battery.py --self-check          # grade the references, touch no model
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import requests

MAX_TOKENS = 3500
TEMPERATURE = 0.0


# --------------------------------------------------------------------------- transport

def chat(args, messages, **extra):
    payload = {"model": args.model, "messages": messages,
               "temperature": TEMPERATURE, "max_tokens": args.max_tokens}
    payload.update(extra)
    started = time.time()
    try:
        resp = requests.post(args.base_url.rstrip("/") + "/v1/chat/completions",
                             json=payload, timeout=args.timeout)
        total = time.time() - started
        if resp.status_code != 200:
            return {"ok": False, "error": "HTTP %d: %s" % (resp.status_code, resp.text[:300]),
                    "total_s": total}
        doc = resp.json()
    except Exception as exc:                                  # noqa: BLE001
        return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc),
                "total_s": time.time() - started}
    choice = (doc.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    return {"ok": True, "text": message.get("content") or "",
            "reasoning": message.get("reasoning") or message.get("reasoning_content") or "",
            "tool_calls": message.get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason"),
            "usage": doc.get("usage") or {}, "total_s": total}


def code_block(text, lang="python"):
    fences = re.findall(r"```(?:%s)?\s*\n(.*?)```" % lang, text or "", re.S)
    if fences:
        return fences[-1]
    return text or ""


def json_object(text):
    """The last top-level {...} in the reply, or None."""
    text = text or ""
    for candidate in reversed(re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.S)):
        try:
            return json.loads(candidate)
        except Exception:                                     # noqa: BLE001
            pass
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(text[start:i + 1])
                except Exception:                             # noqa: BLE001
                    start = None
    return None


def run_python(source, harness, timeout=40):
    """Run `source` then `harness` in one interpreter; (ok, detail)."""
    with tempfile.TemporaryDirectory() as tmp:
        mod = Path(tmp) / "answer_mod.py"
        mod.write_text(source, encoding="utf-8")
        test = Path(tmp) / "hidden_tests.py"
        test.write_text(harness, encoding="utf-8")
        try:
            done = subprocess.run([sys.executable, str(test)], cwd=tmp, capture_output=True,
                                  text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, "hidden tests timed out after %ss" % timeout
        if done.returncode == 0:
            return True, (done.stdout.strip().splitlines() or ["pass"])[-1][:200]
        return False, (done.stderr.strip() or done.stdout.strip())[-400:].replace("\n", " | ")


# --------------------------------------------------------------------------- 1 combinatorics

def t1_combinatorics(args):
    """Length-8 strings over {A,B,C,D}: no two equal adjacent, at least two 'A'."""
    import itertools
    total = 0
    for chars in itertools.product("ABCD", repeat=8):
        if any(chars[i] == chars[i + 1] for i in range(7)):
            continue
        if chars.count("A") < 2:
            continue
        total += 1
    prompt = (
        "Count the 8-character strings over the alphabet {A, B, C, D} that satisfy BOTH:\n"
        "  (a) no two adjacent characters are equal;\n"
        "  (b) the string contains at least two 'A's.\n"
        "Work it out exactly (a recurrence, inclusion-exclusion, or a careful case split). "
        "Then end your reply with a final line of exactly the form: ANSWER: <integer>")
    res = chat(args, [{"role": "user", "content": prompt}])
    if not res.get("ok"):
        return False, res["error"], {}
    found = re.findall(r"ANSWER:\s*(\d+)", res["text"] + "\n" + res.get("reasoning", ""))
    got = int(found[-1]) if found else None
    return got == total, "expected %d, model %s" % (total, got), {"expected": total, "got": got}


# --------------------------------------------------------------------------- 2 asyncio race

BUGGY_ASYNC = '''import asyncio


class Counter:
    def __init__(self):
        self.value = 0

    async def increment(self):
        current = self.value
        await asyncio.sleep(0)
        self.value = current + 1


async def run(n):
    counter = Counter()
    await asyncio.gather(*(counter.increment() for _ in range(n)))
    return counter.value
'''

ASYNC_TESTS = '''import asyncio
import answer_mod


def main():
    assert asyncio.iscoroutinefunction(answer_mod.Counter.increment), \\
        "Counter.increment must stay a coroutine function"
    for n in (2, 50, 200, 1000):
        got = asyncio.run(answer_mod.run(n))
        assert got == n, "run(%d) returned %r, the increments were lost" % (n, got)
    counter = answer_mod.Counter()
    async def burst():
        await asyncio.gather(*[counter.increment() for _ in range(500)])
        return counter.value
    assert asyncio.run(burst()) == 500, "500 gathered increments lost updates"
    print("pass: no lost updates at 2/50/200/1000/500 concurrent increments")


main()
'''


def t2_async_race(args):
    prompt = (
        "This module loses increments: `run(200)` returns less than 200 because the "
        "coroutine yields between reading and writing the counter.\n\n"
        "```python\n%s```\n"
        "Diagnose the race and return the complete FIXED module in one ```python block. "
        "`Counter.increment` must stay an `async def`, and `run(n)` must return exactly n "
        "for any n. Do not change the public names." % BUGGY_ASYNC)
    res = chat(args, [{"role": "user", "content": prompt}])
    if not res.get("ok"):
        return False, res["error"], {}
    ok, detail = run_python(code_block(res["text"]), ASYNC_TESTS)
    return ok, detail, {"finish_reason": res["finish_reason"]}


# --------------------------------------------------------------------------- 3 SQL windows

SALES_ROWS = [
    ("ann", "north", "2026-01-05", 120.0), ("ann", "north", "2026-02-11", 80.5),
    ("bob", "north", "2026-01-19", 200.0), ("bob", "north", "2026-03-02", None),
    ("cal", "north", "2026-02-02", 300.0), ("cal", "north", "2026-02-27", 0.0),
    ("dee", "south", "2026-01-09", 90.0), ("dee", "south", "2026-03-15", 110.0),
    ("eve", "south", "2026-02-20", 200.0), ("eve", "south", "2026-03-21", None),
    ("fay", "south", "2026-01-30", 140.0), ("gus", "south", "2026-02-14", 140.0),
    ("hal", "west", "2026-01-01", 10.0), ("hal", "west", "2026-02-01", 10.0),
]

SQL_PROMPT = (
    "SQLite 3 has this table:\n"
    "  sales(rep TEXT NOT NULL, region TEXT NOT NULL, day TEXT NOT NULL, amount REAL)\n"
    "rowid 1..%d as listed in the instructions below, with NULL amounts possible.\n\n"
    "Rows (rep, region, day, amount):\n%s\n\n"
    "Write ONE SQLite SELECT that returns four columns: region, rep, total, rnk, where\n"
    "  total = SUM(amount) over that rep inside that region, IGNORING NULL amounts;\n"
    "  rnk   = the dense rank of that rep inside its region by total DESC;\n"
    "keep only rows whose rank is 1 or 2 (ties therefore keep every rep at that rank),\n"
    "and order the result by region ASC, rnk ASC, rep ASC.\n"
    "Return only the query in a ```sql block, no explanation.")


def sql_reference():
    by_rep = {}
    for rep, region, _day, amount in SALES_ROWS:
        if amount is None:
            continue
        by_rep.setdefault((region, rep), 0.0)
        by_rep[(region, rep)] += amount
    regions = {}
    for (region, rep), total in by_rep.items():
        regions.setdefault(region, []).append((rep, total))
    out = []
    for region, reps in regions.items():
        totals = sorted({t for _r, t in reps}, reverse=True)
        for rep, total in reps:
            rnk = totals.index(total) + 1
            if rnk <= 2:
                out.append((region, rep, total, rnk))
    return sorted(out, key=lambda r: (r[0], r[3], r[1]))


def t3_sql(args):
    rows_text = "\n".join("%d: (%r, %r, %r, %r)" % (i + 1, *row)
                          for i, row in enumerate(SALES_ROWS))
    prompt = SQL_PROMPT % (len(SALES_ROWS), rows_text)
    res = chat(args, [{"role": "user", "content": prompt}])
    if not res.get("ok"):
        return False, res["error"], {}
    query = re.findall(r"```(?:sql)?\s*\n(.*?)```", res["text"], re.S)
    sql = (query[-1] if query else res["text"]).strip().rstrip(";")
    if not sql:
        return False, "no SQL returned", {}
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE sales(rep TEXT NOT NULL, region TEXT NOT NULL, "
                "day TEXT NOT NULL, amount REAL)")
    con.executemany("INSERT INTO sales(rep, region, day, amount) VALUES (?, ?, ?, ?)",
                    SALES_ROWS)
    try:
        got = con.execute(sql).fetchall()
    except Exception as exc:                                  # noqa: BLE001
        return False, "query failed: %s" % exc, {"sql": sql[:400]}
    want = sql_reference()
    got_cmp = sorted([(r[0], r[1], round(float(r[2]), 6), int(r[3])) for r in got],
                     key=lambda r: (r[0], r[3], r[1]))
    want_cmp = [(r[0], r[1], round(r[2], 6), r[3]) for r in want]
    ok = got_cmp == want_cmp
    detail = "rows match (%d)" % len(want) if ok else "want %s\ngot  %s" % (want_cmp, got_cmp)
    return ok, detail[:600], {"rows": len(got), "sql": sql[:300]}


# --------------------------------------------------------------------------- 4 nested JSON

DOC = {
    "order": {"id": "A-4471", "placed": "2026-11-03T09:12:44Z",
              "customer": {"name": "Ada Lovelace", "tier": "gold",
                           "emails": ["ada@example.com", "ada.l@work.example"]}},
    "lines": [{"sku": "KB-01", "qty": 2, "unit": 49.9},
              {"sku": "MS-07", "qty": 1, "unit": 129.0},
              {"sku": "KB-01", "qty": 1, "unit": 49.9}],
    "shipping": {"method": "express", "cost": None},
    "notes": [{"code": "GIFT", "text": "wrap"}, {"code": "SIG", "text": "signature"}],
}


def json_reference():
    revenue = {}
    for line in DOC["lines"]:
        revenue[line["sku"]] = round(revenue.get(line["sku"], 0.0)
                                     + line["qty"] * line["unit"], 6)
    return {
        "order_id": DOC["order"]["id"],
        "customer_name": DOC["order"]["customer"]["name"],
        "customer_tier": DOC["order"]["customer"]["tier"],
        "primary_email": DOC["order"]["customer"]["emails"][0],
        "total_items": sum(line["qty"] for line in DOC["lines"]),
        "line_revenue": revenue,
        "shipping_cost": DOC["shipping"]["cost"] if DOC["shipping"]["cost"] is not None else 0.0,
        "note_codes": sorted(note["code"] for note in DOC["notes"]),
    }


def t4_json(args):
    prompt = (
        "From the document below, return exactly one JSON object with these keys and no "
        "others:\n"
        '  "order_id" (string), "customer_name" (string), "customer_tier" (string),\n'
        '  "primary_email" (string, the first address), "total_items" (integer, sum of qty),\n'
        '  "line_revenue" (object sku -> qty*unit summed per sku, rounded to 6 decimals),\n'
        '  "shipping_cost" (number, 0.0 when the document has null),\n'
        '  "note_codes" (array of the note codes, sorted ascending).\n'
        "Reply with only the ```json block.\n\n%s" % json.dumps(DOC, indent=2))
    res = chat(args, [{"role": "user", "content": prompt}])
    if not res.get("ok"):
        return False, res["error"], {}
    got = json_object(res["text"])
    if not isinstance(got, dict):
        return False, "no JSON object in the reply", {}
    want = json_reference()
    problems = []
    for key, value in want.items():
        if key not in got:
            problems.append("missing %s" % key)
            continue
        mine = got[key]
        if isinstance(value, float):
            try:
                if abs(float(mine) - value) > 1e-6:
                    problems.append("%s=%r want %r" % (key, mine, value))
            except Exception:                                 # noqa: BLE001
                problems.append("%s not numeric" % key)
        elif isinstance(value, dict):
            if set(mine) != set(value):
                problems.append("%s keys %r" % (key, sorted(mine)))
            else:
                for sub, sub_value in value.items():
                    try:
                        if abs(float(mine[sub]) - sub_value) > 1e-6:
                            problems.append("%s[%s]=%r want %r"
                                            % (key, sub, mine[sub], sub_value))
                    except Exception:                         # noqa: BLE001
                        problems.append("%s[%s] not numeric" % (key, sub))
        elif mine != value:
            problems.append("%s=%r want %r" % (key, mine, value))
    extra = sorted(set(got) - set(want))
    if extra:
        problems.append("extra keys %r" % extra)
    return not problems, ("exact match" if not problems else "; ".join(problems)[:500]), {}


# --------------------------------------------------------------------------- 5 DP

def dp_reference(a, b, ins=2, dele=3, sub=4):
    prev = [j * ins for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [i * dele]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + dele, cur[j - 1] + ins,
                           prev[j - 1] + (0 if ca == cb else sub)))
        prev = cur
    return prev[-1]


def t5_dp(args):
    rng = random.Random(7)
    a_big = "".join(rng.choice("acgt") for _ in range(220))
    b_big = "".join(rng.choice("acgt") for _ in range(220))
    want_big = dp_reference(a_big, b_big)
    prompt = (
        "Write `def edit_cost(a: str, b: str) -> int` in Python: the Levenshtein distance "
        "with COSTS insert=2, delete=3, substitute=4 (a match costs 0; there is no "
        "transposition operation). It must handle two 500-character strings comfortably, so "
        "keep it O(len(a)*len(b)) time and O(len(b)) extra space. Return only the complete "
        "module in one ```python block.")
    res = chat(args, [{"role": "user", "content": prompt}])
    if not res.get("ok"):
        return False, res["error"], {}
    harness = textwrap.dedent('''
        import answer_mod as m

        def ref(a, b):
            prev = [j * 2 for j in range(len(b) + 1)]
            for i, ca in enumerate(a, 1):
                cur = [i * 3]
                for j, cb in enumerate(b, 1):
                    cur.append(min(prev[j] + 3, cur[j - 1] + 2,
                                   prev[j - 1] + (0 if ca == cb else 4)))
                prev = cur
            return prev[-1]

        cases = ["", "a", "abc", "kitten", "sitting", "zzzz", "abcdefgh", "qwertyuiop"]
        for a in cases:
            for b in cases:
                want = ref(a, b)
                got = m.edit_cost(a, b)
                assert got == want, "edit_cost(%r, %r) = %r, expected %r" % (a, b, got, want)
        big_a, big_b = __BIG_A__, __BIG_B__
        assert m.edit_cost(big_a, big_b) == __WANT__, "large case is wrong"
        print("pass: 64 small cases and a 220x220 case")
    ''').replace("__BIG_A__", repr(a_big)).replace("__BIG_B__", repr(b_big)).replace("__WANT__", str(want_big))
    ok, detail = run_python(code_block(res["text"]), harness, timeout=60)
    return ok, detail, {"expected_large": want_big}


# --------------------------------------------------------------------------- 6 logic

PEOPLE = ("A", "B", "C", "D")


LOGIC_CLAIMS = {
    "A": ("and", [("B", False)]),
    "B": ("and", [("C", True), ("D", False)]),
    "C": ("and", [("A", True)]),
    "D": ("or", [("A", False), ("B", False)]),
}


def logic_holds(knights):
    """A knight's every claim is true; a knave's every claim is false."""
    for speaker, (op, atoms) in LOGIC_CLAIMS.items():
        truths = [((target in knights) == is_knight_claim)
                  for target, is_knight_claim in atoms]
        statement = all(truths) if op == "and" else any(truths)
        if statement != (speaker in knights):
            return False
    return True


LOGIC_TEXT = (
    "Four people A, B, C, D are each either a knight (every statement they make is true) or "
    "a knave (every statement they make is false). Each makes exactly one statement:\n"
    "  A: \"B is a knave.\"\n"
    "  B: \"C is a knight and D is a knave.\"\n"
    "  C: \"A is a knight.\"\n"
    "  D: \"A is a knave or B is a knave.\"\n"
    "\"or\" is inclusive. Deduce who is a knight. Prove the answer is the only consistent "
    "assignment, then end with a final line of exactly the form: KNIGHTS: <letters, sorted>")


def logic_solutions():
    out = []
    for mask in range(16):
        knights = {PEOPLE[i] for i in range(4) if mask & (1 << i)}
        if logic_holds(knights):
            out.append("".join(sorted(knights)))
    return out


def t6_logic(args):
    solutions = logic_solutions()
    res = chat(args, [{"role": "user", "content": LOGIC_TEXT}])
    if not res.get("ok"):
        return False, res["error"], {}
    found = re.findall(r"KNIGHTS:\s*([A-D.,\s]*)", res["text"] + "\n" + res.get("reasoning", ""))
    got = re.sub(r"[^A-D]", "", found[-1]).upper() if found else None
    want = solutions[0] if len(solutions) == 1 else None
    return got == want, "expected %r (%d consistent assignments), model %r" % (
        want, len(solutions), got), {"solutions": solutions}


# --------------------------------------------------------------------------- 7 code review

REVIEW_CODE = ''' 1  import threading
 2
 3  class LevelCache:
 4      """A cache of levels: get_or_compute(key) and top_n(n), largest first."""
 5
 6      def __init__(self):
 7          self._values = {}
 8          self._lock = threading.Lock()
 9
10      def get_or_compute(self, key, compute):
11          if key not in self._values:
12              value = compute(key)
13              self._values[key] = value
14          return self._values[key]
15
16      def top_n(self, n):
17          ordered = sorted(self._values.items(), key=lambda kv: kv[1], reverse=True)
18          out = []
19          for i in range(len(ordered) - n):
20              out.append(ordered[i])
21          return out
'''


def t7_review(args):
    prompt = (
        "Review this module. It has exactly TWO defects: one subtle off-by-one, and one "
        "race condition. `top_n(n)` must return the n largest entries, largest first.\n\n"
        "%s\n"
        "Reply with only a ```json block: {\"findings\": [{\"line\": <int>, \"kind\": "
        "\"off_by_one\"}, {\"line\": <int>, \"kind\": \"race_condition\"}]} where <line> is "
        "the numbered line that carries each defect." % REVIEW_CODE)
    res = chat(args, [{"role": "user", "content": prompt}])
    if not res.get("ok"):
        return False, res["error"], {}
    got = json_object(res["text"])
    want = {19: "off_by_one", 11: "race_condition"}
    if not isinstance(got, dict) or not isinstance(got.get("findings"), list):
        return False, "no findings JSON", {}
    found = {}
    for item in got["findings"]:
        if isinstance(item, dict):
            try:
                found[int(item.get("line"))] = str(item.get("kind"))
            except Exception:                                 # noqa: BLE001
                pass
    ok = found == want
    return ok, ("both findings exact" if ok else "want %r, model %r" % (want, found)), {}


# --------------------------------------------------------------------------- 8 tool use

TOOLS = [
    {"type": "function", "function": {
        "name": "get_fx_rate",
        "description": "The current exchange rate from one currency to another.",
        "parameters": {"type": "object", "properties": {
            "base": {"type": "string", "description": "source currency code, e.g. USD"},
            "quote": {"type": "string", "description": "target currency code, e.g. EUR"}},
            "required": ["base", "quote"]}}},
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Current weather for a city in the requested unit.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city", "unit"]}}},
]

TOOL_RESULTS = {"get_fx_rate": {"base": "USD", "quote": "EUR", "rate": 0.92},
                "get_weather": {"city": "Lisbon", "unit": "celsius", "temp": 21.5}}


def t8_tools(args):
    question = ("Convert 250 USD to EUR and tell me Lisbon's temperature in Celsius. Use the "
                "tools for both facts, then answer with only a ```json block: "
                '{"eur": <number>, "lisbon_c": <number>}')
    first = chat(args, [{"role": "user", "content": question}], tools=TOOLS, tool_choice="auto")
    if not first.get("ok"):
        return False, first["error"], {}
    calls = first.get("tool_calls") or []
    if not calls:
        return False, "no tool calls (finish=%s)" % first.get("finish_reason"), {}
    problems, results = [], []
    seen = {}
    for call in calls:
        fn = (call.get("function") or {})
        name = fn.get("name")
        try:
            arguments = json.loads(fn.get("arguments") or "{}")
        except Exception:                                     # noqa: BLE001
            problems.append("%s arguments are not JSON: %r" % (name, fn.get("arguments")))
            arguments = {}
        seen[name] = arguments
        results.append({"role": "tool", "tool_call_id": call.get("id"), "name": name,
                        "content": json.dumps(TOOL_RESULTS.get(name, {"error": "unknown tool"}))})
    if "get_fx_rate" not in seen:
        problems.append("did not call get_fx_rate")
    elif ({str(seen["get_fx_rate"].get("base", "")).upper(),
           str(seen["get_fx_rate"].get("quote", "")).upper()} != {"USD", "EUR"}):
        problems.append("fx arguments %r" % seen["get_fx_rate"])
    if "get_weather" not in seen:
        problems.append("did not call get_weather")
    else:
        weather = seen["get_weather"]
        if str(weather.get("city", "")).strip().lower() != "lisbon":
            problems.append("weather city %r" % weather.get("city"))
        if str(weather.get("unit", "")).strip().lower() != "celsius":
            problems.append("weather unit %r" % weather.get("unit"))
    if problems:
        return False, "; ".join(problems)[:400], {"calls": list(seen)}

    second = chat(args, [{"role": "user", "content": question},
                         {"role": "assistant", "content": "", "tool_calls": calls}] + results)
    if not second.get("ok"):
        return False, second["error"], {}
    answer = json_object(second["text"])
    if not isinstance(answer, dict):
        return False, "no JSON synthesis: %r" % (second["text"] or "")[:200], {"calls": list(seen)}
    try:
        eur = float(answer.get("eur"))
        temp = float(answer.get("lisbon_c"))
    except Exception:                                         # noqa: BLE001
        return False, "answer not numeric: %r" % answer, {}
    ok = abs(eur - 230.0) < 1e-6 and abs(temp - 21.5) < 1e-6
    detail = ("both tool calls exact, synthesis exact" if ok
              else "answer %r, expected eur=230.0 lisbon_c=21.5" % answer)
    return ok, detail, {"eur": eur, "lisbon_c": temp, "calls": list(seen)}


# --------------------------------------------------------------------------- main

TASKS = [
    ("1_combinatorics", "hard multi-step combinatorics, exact integer", t1_combinatorics),
    ("2_async_race", "python asyncio lost-update race, fixed module under hidden tests", t2_async_race),
    ("3_sql_window", "sqlite window function with ties and NULLs", t3_sql),
    ("4_json_extract", "nested JSON extraction, exact schema", t4_json),
    ("5_dp_edit_cost", "DP edit distance with custom costs, hidden tests", t5_dp),
    ("6_logic_deduction", "knights and knaves, unique assignment", t6_logic),
    ("7_code_review", "report exact lines of an off-by-one and a race", t7_review),
    ("8_agentic_tools", "two tools, exact arguments, synthesis", t8_tools),
]


def self_check():
    import itertools
    ok = True
    total = sum(1 for chars in itertools.product("ABCD", repeat=8)
                if not any(chars[i] == chars[i + 1] for i in range(7))
                and chars.count("A") >= 2)
    print("1 combinatorics reference: %d" % total)
    solutions = logic_solutions()
    print("6 logic solutions: %r (%s)" % (solutions, "unique" if len(solutions) == 1 else "NOT UNIQUE"))
    ok &= len(solutions) == 1
    print("3 sql reference rows: %d" % len(sql_reference()))
    print("5 dp reference kitten/sitting: %d" % dp_reference("kitten", "sitting"))
    print("4 json reference: %s" % json.dumps(json_reference(), sort_keys=True))
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen4-gsq-128k")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--only", default=None, help="comma list of task ids to run")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)

    if args.self_check:
        return self_check()

    wanted = None if not args.only else {part.strip() for part in args.only.split(",")}
    report = {"harness": "quality_battery", "version": 1,
              "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "target": {"base_url": args.base_url, "model": args.model,
                         "max_tokens": args.max_tokens, "temperature": TEMPERATURE},
              "tasks": []}
    for task_id, label, fn in TASKS:
        if wanted and task_id not in wanted:
            continue
        print("\n== %s  %s" % (task_id, label), flush=True)
        started = time.time()
        try:
            ok, detail, extra = fn(args)
        except Exception as exc:                              # noqa: BLE001
            ok, detail, extra = False, "%s: %s" % (type(exc).__name__, exc), {}
        elapsed = time.time() - started
        print("   %s  %s  (%.1fs)" % ("PASS" if ok else "FAIL", detail[:300], elapsed), flush=True)
        report["tasks"].append({"id": task_id, "label": label, "ok": bool(ok),
                                "detail": detail, "elapsed_s": round(elapsed, 2),
                                "extra": extra})
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    passed = sum(1 for task in report["tasks"] if task["ok"])
    report["summary"] = {"passed": passed, "total": len(report["tasks"]),
                         "score": "%d/%d" % (passed, len(report["tasks"]))}
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nbattery: %s PASS" % report["summary"]["score"])
    return 0 if passed == len(report["tasks"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
