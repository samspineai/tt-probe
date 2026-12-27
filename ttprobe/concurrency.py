"""Concurrency scaling: aggregate throughput vs per-stream latency.

Runs one request per stream at increasing concurrency levels and reports, per
level: aggregate tok/s (server-reported completion tokens / wall time),
per-stream decode medians, TTFT spread, and how many requests needed retries
(rate limiting shows up here first).
"""

import json
import threading
import time
from pathlib import Path

PROMPT = ("Write a detailed multi-paragraph explanation of how {topic} works. "
          "/no_think")
TOPICS = ["a transformer attention head", "GDDR6 memory", "a race condition",
          "public-key cryptography", "a fuel injector", "backpropagation",
          "a bloom filter", "TCP congestion control", "a jet turbine",
          "speculative decoding", "a hash map", "branch prediction",
          "virtual memory", "a Kalman filter", "error-correcting codes",
          "instruction pipelining"]


def _one_stream(client, idx, max_tokens, results):
    t0 = time.time()
    try:
        res = client.chat(PROMPT.format(topic=TOPICS[idx % len(TOPICS)]),
                          max_tokens=max_tokens, stream=True)
        results[idx] = {
            "ok": True, "start": t0, "end": time.time(),
            "ttft_s": res["ttft_s"],
            "completion_tokens": (res["usage"] or {}).get("completion_tokens", 0),
        }
    except Exception as e:
        results[idx] = {"ok": False, "start": t0, "end": time.time(),
                        "error": f"{type(e).__name__}: {e}"}


def run_level(client, concurrency, max_tokens=256):
    results = {}
    retries_before = getattr(client, "retry_count", 0)
    threads = [threading.Thread(target=_one_stream,
                                args=(client, i, max_tokens, results))
               for i in range(concurrency)]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t0
    ok = [r for r in results.values() if r.get("ok")]
    toks = sum(r["completion_tokens"] for r in ok)
    ttfts = sorted(r["ttft_s"] for r in ok if r["ttft_s"] is not None)

    def med(vals):
        return vals[len(vals) // 2] if vals else None

    per_stream = []
    for r in ok:
        dur = r["end"] - r["start"] - (r["ttft_s"] or 0)
        if dur > 0 and r["completion_tokens"] > 1:
            per_stream.append((r["completion_tokens"] - 1) / dur)
    return {
        "concurrency": concurrency,
        "ok": len(ok), "failed": concurrency - len(ok),
        "errors": [r["error"] for r in results.values() if not r.get("ok")][:3],
        "wall_s": round(wall, 2),
        "total_completion_tokens": toks,
        "aggregate_tok_s": round(toks / wall, 1) if wall > 0 else None,
        "per_stream_decode_med": round(med(sorted(per_stream)), 1) if per_stream else None,
        "ttft_med_s": round(med(ttfts), 2) if ttfts else None,
        "ttft_max_s": round(ttfts[-1], 2) if ttfts else None,
        "retries": getattr(client, "retry_count", 0) - retries_before,
    }


def run_sweep(client, out_path, levels=(1, 2, 4, 8, 16), max_tokens=256, pause_s=20):
    out = Path(out_path)
    with out.open("a") as f:
        for lvl in levels:
            row = run_level(client, lvl, max_tokens)
            row["ts"] = time.time()
            row["model"] = client.model
            f.write(json.dumps(row) + "\n")
            f.flush()
            yield row
            time.sleep(pause_s)


# --- Roofline ---

# Per-chip specs (published): DRAM bandwidth GB/s, DRAM capacity GB.
DEVICE_SPECS = {
    "n150":   {"chips": 1, "bw_gbs": 288, "mem_gb": 12},
    "n300":   {"chips": 2, "bw_gbs": 288, "mem_gb": 24},
    "t3k":    {"chips": 8, "bw_gbs": 288, "mem_gb": 96},
    "p150":   {"chips": 1, "bw_gbs": 512, "mem_gb": 32},
    "p150x4": {"chips": 4, "bw_gbs": 512, "mem_gb": 128},
    "p150x8": {"chips": 8, "bw_gbs": 512, "mem_gb": 256},
}


def roofline(params_b, device, measured_tok_s=None, bytes_per_param=1.0625):
    """Memory-bandwidth roofline for single-stream decode.

    Decode reads every weight once per token; with tensor parallelism each chip
    reads its shard concurrently, so ceiling = total_bandwidth / weight_bytes.
    bytes_per_param defaults to BFP8 (8-bit mantissa + shared exponent).
    """
    spec = DEVICE_SPECS[device]
    weight_gb = params_b * bytes_per_param
    total_bw = spec["chips"] * spec["bw_gbs"]
    ceiling = total_bw / weight_gb
    out = {
        "device": device,
        "params_b": params_b,
        "weights_gb_bfp8": round(weight_gb, 1),
        "fits_in_memory": weight_gb < spec["mem_gb"] * 0.85,
        "total_bw_gbs": total_bw,
        "theoretical_decode_tok_s": round(ceiling, 1),
        "assumes": "memory-bound decode, weights read once/token, no KV/activation traffic",
    }
    if measured_tok_s:
        out["measured_tok_s"] = measured_tok_s
        out["roofline_efficiency"] = f"{100 * measured_tok_s / ceiling:.0f}%"
    return out
