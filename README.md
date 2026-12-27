# tt-probe

Benchmark and quality-eval harness for OpenAI-compatible Tenstorrent endpoints
(TT Console, tt-inference-server, TT-Studio deployments).

**Zero dependencies** — Python 3.9+ stdlib only. All runs are resumable: results
append to `results/*.jsonl` one row at a time, and re-running skips completed work.

## Why

Tenstorrent hardware is served through a vLLM-based OpenAI-compatible stack. This
tool answers, from the outside, the questions a developer evaluating that stack
asks first:

- **How fast is it really?** TTFT, decode tok/s (from server-reported usage, not
  chunk counting), streaming granularity — per prompt length, with medians over repeats.
- **Is the model quality intact?** Tenstorrent serving uses BFP8 quantization;
  a GSM8K accuracy run gives a fast, comparable quality signal against published
  reference numbers for the same model.
- **What are the client-side gotchas?** The client encodes the ones we hit, so
  your first script doesn't break mysteriously (see below).

## Sample results — TT Console, 2026-08-11

Medians of 3 runs, single stream, measured from a residential connection (so
TTFT includes real network latency):

| Model | TTFT | Decode |
|---|---|---|
| Qwen/Qwen3-32B | 0.42–0.73 s | 46.3 tok/s |
| Qwen/Qwen3-VL-32B-Instruct | 0.65–0.76 s | 14.6 tok/s |

GSM8K, Qwen3-32B, first 50 test problems, temperature 0, `/no_think`:
**96% (48/50)** — at/above published reference levels for this model, i.e. no
detectable quality loss from Tenstorrent's quantized serving. Both misses were
classic GSM8K trap questions, not serving artifacts.

Notable: the VL model decodes ~3× slower than the same-size text model across
all prompt lengths.

**Concurrency scaling** (Qwen3-32B, 256-token generations, one request per stream):

| Streams | Aggregate | Per-stream decode | TTFT med/max | Retries (429s) |
|---|---|---|---|---|
| 1 | 40 tok/s | 45.9 tok/s | 0.8 s | 0 |
| 2 | 84 tok/s | 45.6 tok/s | 0.5 s | 0 |
| 4 | **180 tok/s** | 50.5 tok/s | 0.6 s | 0 |
| 8 | 22 tok/s | 49.5 tok/s | 28 / 88 s | 18 |
| 16 | 26 tok/s | 50.1 tok/s | 94 / 154 s | 31 |

Reading: batching is free through 4 streams — aggregate scales linearly with
zero per-stream penalty, so the hardware is far from saturated at this batch
size. At 8+ streams the Console **rate limiter** (429s + client backoff), not
the hardware, collapses throughput; the true batch ceiling is not observable
through the public endpoint.

**Roofline** (`probe.py roofline`): 32B params in BFP8 ≈ 34 GB of weights;
p150x8 aggregate bandwidth 4,096 GB/s → theoretical single-stream decode
ceiling ≈ 120 tok/s. Measured 46.3 → **~38% of roofline**, i.e. a ~2.6×
kernel-level optimization headroom (some unavoidable: KV traffic, inter-chip
communication).

*Caveat: Console does not disclose which device config serves a model, and
Qwen3-32B has four supported configs (t3k, p150x8, p300x2, galaxy). The 38%
assumes p150x8; the same measurement is 68% on t3k, 77% on p300x2, and 17% on
galaxy. Until the endpoint exposes its hardware, roofline efficiency through
Console is an interval, not a number.*

## Head-to-head: TT Console vs a self-hosted RTX Pro 6000 (2026-08-11)

Same model class (Qwen3-32B, 8-bit weights: TT BFP8 vs NVIDIA FP8), same client
(tt-probe), same prompts and metrics. NVIDIA side: one RTX Pro 6000 Blackwell
Max-Q (96 GB GDDR7, ~1,792 GB/s, 300 W), vLLM 0.25.1, DeepGEMM disabled
(no CUDA toolkit on host — CUTLASS FP8 fallback). TT side: Console cloud
endpoint (hardware config undisclosed; p150x8 assumed for roofline).

| Metric | TT Console | RTX Pro 6000 ×1 |
|---|---|---|
| Single-stream decode | **46.3 tok/s** | 39.6–40.5 tok/s |
| TTFT | 0.42–0.73 s (internet) | 0.09 s (LAN) — not comparable |
| Aggregate @ 4 streams | 180 tok/s | 156 tok/s |
| Aggregate @ 32 streams | unmeasurable (rate limiter) | **1,153 tok/s** (per-stream still 36.9) |
| GSM8K (n=50, temp 0) | 96% | 98% |
| Roofline efficiency | 38% *(17–77% — hardware undisclosed)* | **76%** (known denominator) |

Reading:

- **TT wins single-stream latency-critical decode** (46 vs 40 tok/s) — its
  assumed 2.3× aggregate-bandwidth advantage overcomes a ~2× software-efficiency
  deficit, but only barely.
- **NVIDIA wins throughput and efficiency decisively**: one GPU sustained
  1,153 tok/s at 32 streams with per-stream decode nearly unchanged; vLLM ran
  at ~76% of its bandwidth roofline vs TT's ~38% (if p150x8).
- **Quality is equivalent** (96% vs 98% GSM8K, both misses = trap questions;
  n=50, not significant).
- Fairness caveats, both directions: TT is a managed multi-tenant(?) cloud
  endpoint we can't tune, its rate limiter hides the hardware's real batch
  ceiling, and its device config is undisclosed; the NVIDIA number is slightly
  below its own best (DeepGEMM off), and TTFT comparison is meaningless across
  internet vs LAN.

## Usage

```bash
export TT_API_KEY=sk-tt-...
# optional: export TT_BASE_URL=https://console.tenstorrent.com/v1

python3 probe.py models
python3 probe.py bench --model Qwen/Qwen3-32B --repeats 3
python3 probe.py gsm8k --model Qwen/Qwen3-32B --n 50
python3 probe.py summary

# no API key needed: check if any HF model is supported on TT hardware
python3 probe.py compat --model Qwen/Qwen3-14B
```

`compat` answers "will this Hugging Face model run on Tenstorrent?" from
tt-inference-server's live model-support matrix: **SUPPORTED** (exact match, with
device configs), **LIKELY** (same architecture as a supported model), or
**UNKNOWN** (expect real bring-up work — bounty territory).

## Endpoint gotchas this client handles (measured on TT Console, Aug 2026)

1. **WAF blocks Python's default User-Agent** — `Python-urllib/3.x` gets an
   opaque 403. Any real UA passes. The client always sets one.
2. **Tight rate limits** — 429 after a handful of rapid requests. The client
   retries with exponential backoff and honors `Retry-After`; the harness paces
   requests between runs.
3. **Reasoning-model output routing** — Qwen3's thinking goes to
   `reasoning_content`; with a small `max_tokens` the visible `content` comes
   back empty with `finish_reason: length`. The client surfaces both fields, and
   the eval prompts use `/no_think`.
4. **Initial stream buffering** — the first tokens can arrive coalesced into
   large chunks; longer generations stream per-token. Decode rates are computed
   from server-reported `usage` (via `stream_options.include_usage`), not chunk
   counts.

## Layout

- `probe.py` — CLI
- `ttprobe/client.py` — minimal client (retries, streaming, reasoning fields)
- `ttprobe/bench.py` — latency/throughput/granularity benchmark
- `ttprobe/compat.py` — HF model → TT compatibility verdict (live support matrix + HF config)
- `ttprobe/gsm8k.py` — GSM8K accuracy eval (fetches test split via the HF
  datasets-server API; cached locally)
- `results/` — JSONL rows + caches (gitignored except summaries you choose to commit)
