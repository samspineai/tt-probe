"""Black-box performance profile of an endpoint via latency curves.

Two experiments, both pure API-side:
  1. Prefill curve: TTFT vs prompt length -> prefill throughput (slope) and
     fixed overhead (intercept); also discovers the served context limit.
  2. Decode-vs-context: decode tok/s after prefixes of increasing length.
     Fit seconds/token = a + b*context: `a` is weight-read + overhead,
     `b` is per-context-token KV read cost -> attention efficiency.

Prompts are pseudo-randomized per request to defeat server-side prefix caching.
"""

import json
import random
import time
from pathlib import Path

WORDS = ("river stone market copper wheat lantern harbor meadow anvil cedar "
         "signal branch mirror canyon velvet timber saddle ribbon falcon "
         "quarry ledger compass barrel spindle").split()


def _filler(n_words, seed):
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


def _fit_line(xs, ys):
    n = len(xs)
    if n < 2:
        return None, None
    mx, my = sum(xs) / n, sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return None, None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    return my - b * mx, b


def prefill_curve(client, out_path, target_tokens=(128, 256, 512, 1024, 2048,
                                                   4096, 8192, 16384, 32768),
                  reps=2, pause_s=6):
    out = Path(out_path)
    rows = []
    with out.open("a") as f:
        for tgt in target_tokens:
            for rep in range(reps):
                # ~0.75 words/token for filler text; exact count comes from usage
                prompt = (_filler(int(tgt * 0.72), seed=hash((tgt, rep, time.time_ns()))) +
                          "\nReply with the single word: done. /no_think")
                try:
                    res = client.chat(prompt, max_tokens=8, stream=True)
                except Exception as e:
                    row = {"exp": "prefill", "target": tgt, "rep": rep,
                           "error": f"{type(e).__name__}: {e}"[:200], "ts": time.time()}
                    f.write(json.dumps(row) + "\n"); f.flush()
                    yield row
                    break  # don't retry larger sizes after a hard failure at this size
                pt = (res["usage"] or {}).get("prompt_tokens")
                row = {"exp": "prefill", "target": tgt, "rep": rep,
                       "prompt_tokens": pt, "ttft_s": res["ttft_s"],
                       "ts": time.time()}
                rows.append(row)
                f.write(json.dumps(row) + "\n"); f.flush()
                yield row
                time.sleep(pause_s)
    good = [r for r in rows if r.get("ttft_s")]
    xs = [r["prompt_tokens"] for r in good]
    ys = [r["ttft_s"] for r in good]
    c, slope = _fit_line(xs, ys)
    if slope and slope > 0:
        yield {"exp": "prefill_fit", "n": len(good),
               "overhead_s": round(c, 3),
               "prefill_tok_s": round(1 / slope, 1),
               "max_prompt_tokens_ok": max(xs)}


def decode_curve(client, out_path, contexts=(128, 1024, 2048, 4096, 8192),
                 gen_tokens=200, reps=2, pause_s=6):
    out = Path(out_path)
    rows = []
    with out.open("a") as f:
        for ctx in contexts:
            for rep in range(reps):
                prompt = (_filler(int(ctx * 0.72), seed=hash((ctx, rep, time.time_ns()))) +
                          "\nWrite a long story about these words. /no_think")
                try:
                    res = client.chat(prompt, max_tokens=gen_tokens, stream=True)
                except Exception as e:
                    row = {"exp": "decode", "context": ctx, "rep": rep,
                           "error": f"{type(e).__name__}: {e}"[:200], "ts": time.time()}
                    f.write(json.dumps(row) + "\n"); f.flush()
                    yield row
                    break
                u = res["usage"] or {}
                ct = u.get("completion_tokens", 0)
                decode = None
                if ct > 1 and res["ttft_s"] and res["wall_s"] > res["ttft_s"]:
                    decode = (ct - 1) / (res["wall_s"] - res["ttft_s"])
                row = {"exp": "decode", "context": ctx, "rep": rep,
                       "prompt_tokens": u.get("prompt_tokens"),
                       "completion_tokens": ct,
                       "decode_tok_s": round(decode, 2) if decode else None,
                       "ts": time.time()}
                rows.append(row)
                f.write(json.dumps(row) + "\n"); f.flush()
                yield row
                time.sleep(pause_s)
    good = [r for r in rows if r.get("decode_tok_s")]
    xs = [r["prompt_tokens"] for r in good]
    ys = [1.0 / r["decode_tok_s"] for r in good]  # seconds per token
    a, b = _fit_line(xs, ys)
    if a is not None:
        yield {"exp": "decode_fit", "n": len(good),
               "sec_per_tok_at_zero_ctx": round(a, 5),
               "tok_s_at_zero_ctx": round(1 / a, 1) if a > 0 else None,
               "kv_cost_us_per_ctx_token": round(b * 1e6, 4)}
