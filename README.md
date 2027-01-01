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
- **Is the model quality intact?** Tenstorrent serving uses BFP8 quantization
  (our understanding; the endpoint does not report it). A GSM8K accuracy run
  gives a fast quality signal. A small run cannot show a small loss.
- **What are the client-side gotchas?** The client encodes the ones we hit, so
  your first script doesn't break mysteriously (see below).

## Sample results — TT Console, 2026-08-11

Medians of 3 runs, single stream, measured from a residential connection (so
TTFT includes real network latency). Raw result rows are not published in this
repository (`results/` is gitignored), so the numbers below cannot be checked
against a file here.

| Model | TTFT | Decode |
|---|---|---|
| Qwen/Qwen3-32B | 0.42–0.73 s | 46.3 tok/s |
| Qwen/Qwen3-VL-32B-Instruct | 0.65–0.76 s | 14.6 tok/s |

GSM8K, Qwen3-32B, first 50 test problems, temperature 0, `/no_think`:
**96% (48/50)**; too few to detect a quality change. No full-precision run of
the same prompts was made for comparison. We read both misses as classic GSM8K
trap questions; the answer rows are not published.

Decode tok/s is (completion tokens - 1) / (time after the first chunk). The
Console's first chunk can hold several tokens (gotcha 4 below), which would
overstate its decode rate by an amount we did not measure.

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

Reading: aggregate scaled about linearly to 4 streams in one run (each level
was run once, and per-stream decode moves by about 10% between levels). From
outside we cannot tell whether the streams shared one device, so this says
nothing firm about how loaded the hardware is. At 8+ streams the Console **rate limiter** (429s + client backoff), not
the hardware, collapses throughput; the true batch ceiling is not observable
through the public endpoint.

**Roofline** (`probe.py roofline`): 32B params in BFP8 ≈ 34 GB of weights;
p150x8 aggregate bandwidth 4,096 GB/s → theoretical single-stream decode
ceiling ≈ 120 tok/s. Measured 46.3 → **~38% of roofline**. That would mean
about 2.6× headroom (some unavoidable: KV traffic, inter-chip communication),
but it is an estimate from assumed hardware and a weight-read-bound model, not
a measurement. The per-chip bandwidth figures in `ttprobe/concurrency.py` have
no source cited.

*Caveat: Console does not disclose which device config serves a model, and
Qwen3-32B has four supported configs (t3k, p150x8, p300x2, galaxy). The 38%
assumes p150x8; the same measurement is 68% on t3k, 77% on p300x2, and 17% on
galaxy. Until the endpoint exposes its hardware, roofline efficiency through
Console is an interval, not a number. The p300x2 and galaxy figures are not in
the shipped device table, so `probe.py roofline` cannot reproduce them.*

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
| Roofline efficiency | 38% *(17–77% — hardware undisclosed)* | **76%** (no GPU entry in the shipped device table, so `probe.py roofline` cannot reproduce it) |

Reading:

- **TT measured higher on single-stream decode** (46 vs 40 tok/s), with a
  caveat: the Console's first chunk can hold several tokens, which would
  overstate its rate, so the two rates may not be like for like. The 2.3×
  aggregate-bandwidth advantage and ~2× software-efficiency deficit are
  estimates from the assumed p150x8 config.
- **NVIDIA wins throughput and efficiency decisively**: one GPU sustained
  1,153 tok/s at 32 streams with per-stream decode nearly unchanged; vLLM ran
  at ~76% of its bandwidth roofline vs TT's ~38% (if p150x8; both are
  estimates).
- **Quality looks similar** (96% vs 98% GSM8K, both misses = trap questions;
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

`compat` answers "will this Hugging Face model run on Tenstorrent?":
**SUPPORTED** (exact match in tt-inference-server's live model-support matrix,
with device configs), **LIKELY** (same architecture as a supported model, from
a fixed table in `ttprobe/compat.py` that can go stale), or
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
- `results/` — JSONL rows + caches (gitignored except summaries you choose to commit; none are committed here)
