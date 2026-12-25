"""Generation backends: local Hugging Face, or an OpenAI-compatible server."""

from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence


@dataclass
class GenResult:
    text: str
    latency_s: float
    new_tokens: int


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def summarize(results: Sequence[GenResult], wall_s: float) -> dict[str, float]:
    if not results or wall_s <= 0:
        raise ValueError("results and a positive wall time are required")
    latencies = [item.latency_s for item in results]
    return {
        "requests": float(len(results)),
        "wall_s": wall_s,
        "latency_p50_s": _percentile(latencies, 0.5),
        "latency_p95_s": _percentile(latencies, 0.95),
        "throughput_tokens_per_sec": sum(item.new_tokens for item in results) / wall_s,
    }


class HTTPBackend:
    """Calls /v1/completions on any OpenAI-compatible server, such as your engine."""

    def __init__(self, url: str, model: str, concurrency: int = 8, timeout: float = 120.0):
        self.url = url.rstrip("/") + "/v1/completions"
        self.model = model
        self.concurrency = concurrency
        self.timeout = timeout

    def _one(self, prompt: str, max_new_tokens: int) -> GenResult:
        body = json.dumps(
            {"model": self.model, "prompt": prompt, "max_tokens": max_new_tokens, "temperature": 0}
        ).encode("utf-8")
        request = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        latency = time.perf_counter() - start
        tokens = int(payload.get("usage", {}).get("completion_tokens", 0))
        return GenResult(payload["choices"][0]["text"], latency, tokens)

    def generate(self, prompts: Sequence[str], max_new_tokens: int = 64) -> list[GenResult]:
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(lambda prompt: self._one(prompt, max_new_tokens), prompts))


class HFBackend:
    """Batched greedy generation with a local checkpoint."""

    def __init__(self, model_path: str, device: str = "auto", batch_size: int = 8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from apdf.device import pick_device

        self.torch = torch
        self.device = pick_device(device)
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_path).to(self.device).eval()

    def generate(self, prompts: Sequence[str], max_new_tokens: int = 64) -> list[GenResult]:
        results: list[GenResult] = []
        for start in range(0, len(prompts), self.batch_size):
            batch = list(prompts[start : start + self.batch_size])
            encoded = self.tokenizer(batch, return_tensors="pt", padding=True).to(self.device)
            begin = time.perf_counter()
            with self.torch.no_grad():
                output = self.model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            elapsed = time.perf_counter() - begin
            new = output[:, encoded["input_ids"].shape[1] :]
            for row in new:
                results.append(
                    GenResult(self.tokenizer.decode(row, skip_special_tokens=True), elapsed, int(row.shape[0]))
                )
        return results
