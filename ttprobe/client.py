"""Minimal OpenAI-compatible client for Tenstorrent Console, stdlib only.

Encodes the gotchas we measured on console.tenstorrent.com (2026-08-11):
- A real User-Agent is required (default Python-urllib UA gets a WAF 403).
- 429s arrive after a handful of rapid requests; retry with backoff.
- Streaming chunks are coarsely buffered; reasoning models put text in
  `reasoning_content` and may leave `content` empty at finish_reason=length.
"""

import json
import time
import random
import urllib.request
import urllib.error

USER_AGENT = "tt-probe/0.1"


class TTClient:
    def __init__(self, base_url, api_key, model, max_retries=6, timeout=180):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout
        self.retry_count = 0  # cumulative 429/5xx retries, for rate-limit visibility

    def _request(self, path, body):
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": USER_AGENT,
            },
        )
        last_err = None
        for attempt in range(self.max_retries):
            try:
                return urllib.request.urlopen(req, timeout=self.timeout)
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (429, 500, 502, 503, 504):
                    self.retry_count += 1
                    retry_after = e.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after else min(60, 2 ** attempt + random.random())
                    time.sleep(delay)
                    continue
                raise
        raise last_err

    def models(self):
        req = urllib.request.Request(
            self.base_url + "/models",
            headers={"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return [m["id"] for m in json.load(r)["data"]]

    def chat(self, prompt, max_tokens=512, stream=True, system=None, temperature=None):
        """Returns a dict with text, reasoning, usage, and timing/chunk stats."""
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "stream": stream}
        if temperature is not None:
            body["temperature"] = temperature
        if stream:
            body["stream_options"] = {"include_usage": True}
            return self._chat_stream(body)
        return self._chat_plain(body)

    def _chat_plain(self, body):
        t0 = time.time()
        with self._request("/chat/completions", body) as r:
            d = json.loads(r.read().decode(), strict=False)
        msg = d["choices"][0]["message"]
        return {
            "text": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or "",
            "finish_reason": d["choices"][0]["finish_reason"],
            "usage": d.get("usage") or {},
            "wall_s": time.time() - t0,
            "ttft_s": None,
            "chunks": None,
            "chunk_sizes": None,
        }

    def _chat_stream(self, body):
        t0 = time.time()
        ttft = None
        text, reasoning = [], []
        chunk_sizes = []
        usage = {}
        finish = None
        with self._request("/chat/completions", body) as r:
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                d = json.loads(line[6:], strict=False)
                if d.get("usage"):
                    usage = d["usage"]
                if not d.get("choices"):
                    continue
                ch = d["choices"][0]
                finish = ch.get("finish_reason") or finish
                delta = ch.get("delta") or {}
                piece = delta.get("content") or ""
                rpiece = delta.get("reasoning_content") or ""
                if piece or rpiece:
                    if ttft is None:
                        ttft = time.time() - t0
                    chunk_sizes.append(len(piece) + len(rpiece))
                    text.append(piece)
                    reasoning.append(rpiece)
        return {
            "text": "".join(text),
            "reasoning": "".join(reasoning),
            "finish_reason": finish,
            "usage": usage,
            "wall_s": time.time() - t0,
            "ttft_s": ttft,
            "chunks": len(chunk_sizes),
            "chunk_sizes": chunk_sizes,
        }
