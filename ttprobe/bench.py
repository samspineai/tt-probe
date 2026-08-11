"""Latency/throughput/streaming-granularity benchmark. Results append to JSONL."""

import json
import time
from pathlib import Path

PROMPTS = {
    "short": "Write a haiku about silicon. /no_think",
    "medium": "Explain in ~200 words how a systolic array performs matrix multiplication. /no_think",
    "long": "Write a detailed technical explanation of speculative decoding for LLM inference: the draft model, verification, acceptance rates, and when it helps. /no_think",
}
MAX_TOKENS = {"short": 64, "medium": 320, "long": 800}


def run_bench(client, out_path, repeats=3, pause_s=8):
    out = Path(out_path)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                r = json.loads(line)
                done.add((r["model"], r["kind"], r["rep"]))
            except (json.JSONDecodeError, KeyError):
                pass
    with out.open("a") as f:
        for kind, prompt in PROMPTS.items():
            for rep in range(repeats):
                if (client.model, kind, rep) in done:
                    continue
                res = client.chat(prompt, max_tokens=MAX_TOKENS[kind], stream=True)
                ct = (res["usage"] or {}).get("completion_tokens")
                decode = None
                if ct and res["ttft_s"] and res["wall_s"] > res["ttft_s"]:
                    decode = (ct - 1) / (res["wall_s"] - res["ttft_s"])
                row = {
                    "ts": time.time(),
                    "model": client.model,
                    "kind": kind,
                    "rep": rep,
                    "ttft_s": res["ttft_s"],
                    "wall_s": res["wall_s"],
                    "completion_tokens": ct,
                    "decode_tok_s": decode,
                    "chunks": res["chunks"],
                    "mean_chunk_chars": (sum(res["chunk_sizes"]) / len(res["chunk_sizes"])) if res["chunk_sizes"] else None,
                    "finish_reason": res["finish_reason"],
                }
                f.write(json.dumps(row) + "\n")
                f.flush()
                yield row
                time.sleep(pause_s)


def summarize(jsonl_path):
    rows = [json.loads(l) for l in Path(jsonl_path).read_text().splitlines() if l.strip()]
    by = {}
    for r in rows:
        by.setdefault((r["model"], r["kind"]), []).append(r)
    summary = []
    for (model, kind), rs in sorted(by.items()):
        def med(key):
            vals = sorted(r[key] for r in rs if r.get(key) is not None)
            return vals[len(vals) // 2] if vals else None
        summary.append({
            "model": model, "kind": kind, "n": len(rs),
            "ttft_s_med": med("ttft_s"), "decode_tok_s_med": med("decode_tok_s"),
            "chunks_med": med("chunks"), "mean_chunk_chars_med": med("mean_chunk_chars"),
        })
    return summary
