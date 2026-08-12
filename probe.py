#!/usr/bin/env python3
"""tt-probe: benchmark + quality-eval harness for OpenAI-compatible Tenstorrent endpoints.

Usage:
  python3 probe.py bench   --model Qwen/Qwen3-32B [--repeats 3]
  python3 probe.py gsm8k   --model Qwen/Qwen3-32B [--n 50]
  python3 probe.py summary
  python3 probe.py models

Env: TT_API_KEY (required), TT_BASE_URL (default https://console.tenstorrent.com/v1)
Stdlib only. All results append to results/*.jsonl and runs are resumable.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ttprobe.client import TTClient
from ttprobe import bench, gsm8k, compat, concurrency, profile as bbprofile

RESULTS = Path(__file__).parent / "results"


def get_client(model):
    key = os.environ.get("TT_API_KEY")
    if not key:
        sys.exit("Set TT_API_KEY")
    base = os.environ.get("TT_BASE_URL", "https://console.tenstorrent.com/v1")
    return TTClient(base, key, model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bench", "gsm8k", "summary", "models", "compat",
                                    "concurrency", "roofline", "profile"])
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--refresh", action="store_true",
                    help="compat: re-fetch the support matrix from GitHub")
    ap.add_argument("--levels", default="1,2,4,8,16",
                    help="concurrency: comma-separated stream counts")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--device", default="p150x8", help="roofline: TT device config")
    ap.add_argument("--params-b", type=float, default=None,
                    help="roofline: model size in billions (default: parse from name)")
    ap.add_argument("--measured", type=float, default=None,
                    help="roofline: measured single-stream decode tok/s")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    slug = args.model.replace("/", "_")

    if args.cmd == "profile":
        client = get_client(args.model)
        out = RESULTS / f"profile_{slug}.jsonl"
        for row in bbprofile.prefill_curve(client, out):
            print(f"[profile] {json.dumps(row)}", flush=True)
        for row in bbprofile.decode_curve(client, out):
            print(f"[profile] {json.dumps(row)}", flush=True)

    elif args.cmd == "roofline":
        params_b = args.params_b
        if params_b is None:
            import re
            m = re.search(r"(\d+(?:\.\d+)?)[bB]", args.model)
            if not m:
                sys.exit("Can't parse size from model name; pass --params-b")
            params_b = float(m.group(1))
        print(json.dumps(concurrency.roofline(params_b, args.device, args.measured), indent=2))

    elif args.cmd == "concurrency":
        client = get_client(args.model)
        out = RESULTS / f"concurrency_{slug}.jsonl"
        levels = [int(x) for x in args.levels.split(",")]
        for row in concurrency.run_sweep(client, out, levels=levels, max_tokens=args.max_tokens):
            print(f"[conc] c={row['concurrency']}: ok={row['ok']}/{row['concurrency']} "
                  f"aggregate={row['aggregate_tok_s']} tok/s "
                  f"per-stream={row['per_stream_decode_med']} tok/s "
                  f"ttft med/max={row['ttft_med_s']}/{row['ttft_max_s']}s "
                  f"retries={row['retries']}", flush=True)

    elif args.cmd == "compat":
        matrix = compat.fetch_matrix(RESULTS / "support_matrix.json", refresh=args.refresh)
        print(json.dumps(compat.check(args.model, matrix), indent=2))

    elif args.cmd == "models":
        print(json.dumps(get_client(args.model).models(), indent=2))

    elif args.cmd == "bench":
        client = get_client(args.model)
        out = RESULTS / f"bench_{slug}.jsonl"
        for row in bench.run_bench(client, out, repeats=args.repeats):
            print(f"[bench] {row['kind']} rep{row['rep']}: ttft={row['ttft_s']:.2f}s "
                  f"decode={row['decode_tok_s'] and round(row['decode_tok_s'], 1)} tok/s "
                  f"chunks={row['chunks']} finish={row['finish_reason']}", flush=True)
        print(json.dumps(bench.summarize(out), indent=2))

    elif args.cmd == "gsm8k":
        client = get_client(args.model)
        out = RESULTS / f"gsm8k_{slug}.jsonl"
        probs = gsm8k.fetch_problems(args.n, RESULTS / "gsm8k_cache.json")
        n_done = 0
        for row in gsm8k.run_eval(client, probs, out):
            n_done += 1
            mark = "OK " if row["correct"] else "MISS"
            print(f"[gsm8k] id={row['id']} {mark} gold={row['gold']} pred={row['pred']} "
                  f"({row['wall_s']:.1f}s, finish={row['finish_reason']})", flush=True)
        print(json.dumps(gsm8k.summarize(out), indent=2))

    elif args.cmd == "summary":
        for f in sorted(RESULTS.glob("bench_*.jsonl")):
            print(f"== {f.name}")
            print(json.dumps(bench.summarize(f), indent=2))
        for f in sorted(RESULTS.glob("gsm8k_*.jsonl")):
            print(f"== {f.name}")
            print(json.dumps(gsm8k.summarize(f), indent=2))


if __name__ == "__main__":
    main()
