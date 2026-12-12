#!/usr/bin/env python3
"""vision_gate.py - real multimodal gate against any live OpenAI-compatible endpoint.

Draws a 400x200 PNG in memory (white background, a red rectangle on the left, a blue
rectangle on the right, the four digits "3060" in black in the middle), sends it as a
data: URL on /v1/chat/completions, and grades the reply by exact match:

    (1) left colour   must contain "red"
    (2) right colour  must contain "blue"
    (3) the digits    must contain "3060"

Nothing here is judged by eye: the image is synthetic and the answer is a string check.
Free VRAM is sampled while the request is in flight (NVML through nvidia-smi when it is
available; skipped silently when it is not).

The image is generated in this file rather than shipped as a base64 blob, so the payload
is reproducible and reviewable: 5x7 block glyphs scaled 8x, 8 px cells, the same
geometry the wave-7 vision probe used.

examples:
    # the deployed 256k profile behind llama-swap, one picture, gate JSON to stdout
    ./vision_gate.py --base-url http://127.0.0.1:11434 --model qwen4-gsq-128k

    # keep the artefact and the raw reply for the record
    ./vision_gate.py --out live_FAST_vision_gate.json --png vision_test_3060.png \\
        --reply-out live_FAST_vision_reply.json

    # a server that needs a bearer token
    ./vision_gate.py --api-key "$OPENAI_API_KEY"

exit status: 0 when the gate passes, 1 when it fails.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zlib

W, H = 400, 200
WHITE = (255, 255, 255)
RED = (0xDC, 0x14, 0x14)
BLUE = (0x14, 0x3C, 0xDC)
BLACK = (0, 0, 0)

RED_BOX = (10, 55, 100, 145)      # x0, y0, x1, y1 (exclusive)
BLUE_BOX = (300, 55, 390, 145)
DIGIT_TOP = 72
DIGIT_LEFT = (112, 160, 208, 256)
CELL = 8                          # 5x7 grid scaled 8x -> 40x56 glyphs

GLYPHS = {
    "0": (".###.",
          "#...#",
          "#...#",
          "#...#",
          "#...#",
          "#...#",
          ".###."),
    "3": ("####.",
          "....#",
          "....#",
          ".###.",
          "....#",
          "....#",
          "####."),
    "6": ("..##.",
          ".#...",
          "#....",
          "####.",
          "#...#",
          "#...#",
          ".###."),
}

PROMPT = ("Look at this image carefully. Answer precisely, one short line each, no preamble: "
          "(1) What colour is the rectangle on the LEFT? "
          "(2) What colour is the rectangle on the RIGHT? "
          "(3) Read the four black digits in the middle left to right, exactly as drawn.")


# --------------------------------------------------------------------------- the picture

def build_png(digits="3060"):
    """Return the PNG bytes for the red / blue / digits test card."""
    pixels = [[WHITE for _ in range(W)] for _ in range(H)]

    def fill(box, colour):
        x0, y0, x1, y1 = box
        for y in range(y0, y1):
            row = pixels[y]
            for x in range(x0, x1):
                row[x] = colour

    fill(RED_BOX, RED)
    fill(BLUE_BOX, BLUE)

    for index, char in enumerate(digits):
        glyph = GLYPHS[char]
        x0 = DIGIT_LEFT[index]
        for cy, row in enumerate(glyph):
            for cx, cell in enumerate(row):
                if cell != "#":
                    continue
                for y in range(DIGIT_TOP + cy * CELL, DIGIT_TOP + (cy + 1) * CELL):
                    line = pixels[y]
                    for x in range(x0 + cx * CELL, x0 + (cx + 1) * CELL):
                        line[x] = BLACK

    raw = bytearray()
    for row in pixels:
        raw.append(0)                                  # filter type 0 (None)
        for colour in row:
            raw.extend(colour)
    compressed = zlib.compress(bytes(raw), 9)

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", compressed)
            + chunk(b"IEND", b""))


# --------------------------------------------------------------------------- the call

def _sampler(stop, samples):
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
            if out:
                samples.append(float(out.splitlines()[0]))
        except Exception:                              # noqa: BLE001 - no NVML, not an error
            return
        time.sleep(0.4)


def run(args):
    png = open(args.png, "rb").read() if args.png else build_png(args.digits)
    body = {
        "model": args.model,
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + base64.b64encode(png).decode()}},
            ],
        }],
    }
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = "Bearer " + args.api_key
    req = urllib.request.Request(args.base_url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)

    samples, stop = [], threading.Event()
    if not args.no_nvml:
        threading.Thread(target=_sampler, args=(stop, samples), daemon=True).start()

    started = time.time()
    status, raw, err = None, None, None
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            status, raw = resp.status, resp.read().decode()
    except Exception as exc:                            # noqa: BLE001
        err = "%s: %s" % (type(exc).__name__, exc)
        try:
            status, raw = exc.code, exc.read().decode()
        except Exception:                              # noqa: BLE001
            pass
    total = time.time() - started
    stop.set()

    reply = reasoning = ""
    if raw:
        try:
            message = json.loads(raw).get("choices", [{}])[0].get("message", {})
            reply = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""
        except Exception as exc:                       # noqa: BLE001
            err = err or "unparseable: %s" % exc

    flat = " ".join(reply.split())
    haystack = (reply + " " + reasoning).lower()
    gate = {
        "endpoint": args.base_url,
        "model": args.model,
        "image": args.png or "generated:%dx%d" % (W, H),
        "digits": args.digits,
        "http_status": status,
        "total_s": round(total, 3),
        "reply": flat[:600],
        "min_free_vram_mib": min(samples) if samples else None,
        "samples": len(samples),
        "error": err,
        "red": "red" in haystack,
        "blue": "blue" in haystack,
        "digits_found": args.digits in (reply + " " + reasoning),
    }
    gate["pass"] = bool(gate["red"] and gate["blue"] and gate["digits_found"] and status == 200)
    return gate, png, raw


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="vision_gate.py",
        description="Real multimodal PNG gate for an OpenAI-compatible endpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:11434",
                   help="OpenAI-compatible root (no /v1 suffix)")
    p.add_argument("--model", default="qwen4-gsq-128k", help="model id to send the picture to")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"),
                   help="bearer token (defaults to $OPENAI_API_KEY)")
    p.add_argument("--png", default=None, help="send this PNG instead of the generated card")
    p.add_argument("--digits", default="3060", help="four digits to draw and then expect")
    p.add_argument("--max-tokens", type=int, default=900, help="room for thinking + answer")
    p.add_argument("--timeout", type=float, default=600.0, help="seconds per request")
    p.add_argument("--out", default=None, help="write the gate JSON here")
    p.add_argument("--reply-out", default=None, help="write the raw HTTP body here")
    p.add_argument("--png-out", default=None, help="write the generated test card here")
    p.add_argument("--no-nvml", action="store_true", help="do not sample free VRAM")
    p.add_argument("--quiet", action="store_true", help="print nothing but the gate JSON")
    args = p.parse_args(argv)

    gate, png, raw = run(args)
    if args.png_out and not args.png:
        with open(args.png_out, "wb") as fh:
            fh.write(png)
    if args.reply_out and raw is not None:
        with open(args.reply_out, "w") as fh:
            fh.write(raw)
    line = json.dumps(gate, indent=1)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(line + "\n")
    print(line)
    if not args.quiet:
        print("\nGATE: %s (red=%s blue=%s digits=%s http=%s, %.3f s, %s MiB free min)"
              % ("PASS" if gate["pass"] else "FAIL", gate["red"], gate["blue"],
                 gate["digits_found"], gate["http_status"], gate["total_s"],
                 gate["min_free_vram_mib"]))
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
