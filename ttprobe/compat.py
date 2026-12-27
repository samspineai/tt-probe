"""HF model -> Tenstorrent compatibility check (v0).

Verdict is based on tt-inference-server's model-support matrix, refreshed live
from GitHub (docs/model_support/llm/ filenames encode model_device pairs), plus
the model's architecture from its HF config.json.

Verdicts:
  SUPPORTED  - exact model in the matrix; lists supported device configs
  LIKELY     - same architecture as a supported model (bring-up usually modest)
  UNKNOWN    - architecture not represented in the matrix (expect real bring-up work)
"""

import json
import re
import urllib.request
from pathlib import Path

MATRIX_URL = (
    "https://api.github.com/repos/tenstorrent/tt-inference-server"
    "/contents/docs/model_support/llm"
)
UA = {"User-Agent": "tt-probe/0.1"}


def fetch_matrix(cache_path, refresh=False):
    cache = Path(cache_path)
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    req = urllib.request.Request(MATRIX_URL, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        names = [e["name"] for e in json.load(r)]
    matrix = {}
    for name in names:
        if not name.endswith(".md") or name == "README.md":
            continue
        stem = name[:-3]
        model, _, device = stem.rpartition("_")
        if model:
            matrix.setdefault(model, []).append(device)
    cache.write_text(json.dumps(matrix, indent=2))
    return matrix


def hf_config(model_id):
    url = f"https://huggingface.co/{model_id}/resolve/main/config.json"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


# Architecture (HF config "architectures"[0]) of each supported-model family.
# Derived from the models present in the support matrix.
_FAMILY_ARCH = {
    "LlamaForCausalLM": ["Llama-3.1-8B", "Llama-3.3-70B-Instruct", "AFM-4.5B",
                         "Falcon3-7B-Instruct"],
    "MistralForCausalLM": ["Mistral-7B-Instruct-v0.3"],
    "Qwen2ForCausalLM": ["Qwen2.5-7B", "Qwen2.5-72B", "QwQ-32B",
                         "Qwen2.5-Coder-32B-Instruct"],
    "Qwen3ForCausalLM": ["Qwen3-8B", "Qwen3-32B", "Qwen3.6-27B"],
    "Gemma3ForCausalLM": ["gemma-3-1b-it"],
    "GptOssForCausalLM": ["gpt-oss-20b", "gpt-oss-120b"],
    "DeepseekV3ForCausalLM": ["DeepSeek-R1-0528"],
}


def check(model_id, matrix):
    """Returns a verdict dict for an HF model id like 'Qwen/Qwen3-32B'."""
    short = model_id.split("/")[-1]
    exact = [m for m in matrix if _norm(m) == _norm(short)]
    if exact:
        m = exact[0]
        return {"model": model_id, "verdict": "SUPPORTED", "matched": m,
                "devices": sorted(matrix[m]),
                "note": "Exact match in tt-inference-server model support matrix."}

    try:
        cfg = hf_config(model_id)
        arch = (cfg.get("architectures") or ["?"])[0]
    except Exception as e:
        return {"model": model_id, "verdict": "ERROR",
                "note": f"Could not fetch HF config.json: {e}"}

    family = _FAMILY_ARCH.get(arch)
    if family:
        siblings = {m: sorted(matrix[m]) for m in family if m in matrix}
        return {"model": model_id, "verdict": "LIKELY", "architecture": arch,
                "supported_siblings": siblings,
                "params_hint": {k: cfg.get(k) for k in
                                ("num_hidden_layers", "hidden_size",
                                 "num_attention_heads", "num_key_value_heads")},
                "note": ("Architecture matches models already running on TT; "
                         "same-arch bring-up is usually modest, but size/context "
                         "must fit the target device.")}

    return {"model": model_id, "verdict": "UNKNOWN", "architecture": arch,
            "note": ("No model with this architecture in the support matrix. "
                     "Expect real TT-NN/tt-transformers bring-up work "
                     "(candidate for a Tenstorrent bounty).")}
