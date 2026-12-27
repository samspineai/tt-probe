"""GSM8K accuracy eval against the TT endpoint. Resumable; one JSONL row per item."""

import json
import re
import time
import urllib.request
from pathlib import Path

ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=openai%2Fgsm8k&config=main&split=test&offset=0&length={n}"
)

PROMPT = (
    "Solve this math problem. Think step by step briefly, then give the final "
    "numeric answer on its own last line in the form '#### <number>'.\n\n{q} /no_think"
)


def fetch_problems(n, cache_path):
    cache = Path(cache_path)
    if cache.exists():
        probs = json.loads(cache.read_text())
        if len(probs) >= n:
            return probs[:n]
    req = urllib.request.Request(ROWS_URL.format(n=n), headers={"User-Agent": "tt-probe/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)
    probs = [
        {"id": row["row_idx"], "question": row["row"]["question"], "answer": row["row"]["answer"]}
        for row in data["rows"]
    ]
    cache.write_text(json.dumps(probs))
    return probs


def extract_final(text):
    m = re.findall(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", text or "")
    if not m:
        # fallback: last number anywhere
        m = re.findall(r"(-?[\d,]+(?:\.\d+)?)", text or "")
    if not m:
        return None
    val = m[-1].replace(",", "").rstrip(".")
    try:
        f = float(val)
        return int(f) if f == int(f) else f
    except ValueError:
        return None


def run_eval(client, problems, out_path, max_tokens=700, pause_s=6):
    out = Path(out_path)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                pass
    with out.open("a") as f:
        for p in problems:
            if p["id"] in done:
                continue
            gold = extract_final(p["answer"])
            res = client.chat(PROMPT.format(q=p["question"]), max_tokens=max_tokens, stream=False, temperature=0)
            pred = extract_final(res["text"] or res["reasoning"])
            row = {
                "id": p["id"],
                "gold": gold,
                "pred": pred,
                "correct": (pred is not None and pred == gold),
                "finish_reason": res["finish_reason"],
                "empty_content": not (res["text"] or "").strip(),
                "wall_s": res["wall_s"],
                "completion_tokens": (res["usage"] or {}).get("completion_tokens"),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            yield row
            time.sleep(pause_s)


def summarize(jsonl_path):
    rows = [json.loads(l) for l in Path(jsonl_path).read_text().splitlines() if l.strip()]
    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else None,
        "empty_content_rate": sum(1 for r in rows if r["empty_content"]) / n if n else None,
        "truncated_rate": sum(1 for r in rows if r["finish_reason"] == "length") / n if n else None,
    }
