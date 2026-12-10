"""Minimal client for opca-inferd's /infill endpoint (standard library only).

Evaluation goes through the production inference path on purpose: the same quantized GGUF, the
same prompt builder and budgets, the LoRA adapter applied by llama.cpp exactly as it will be served.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, List, Optional, Sequence


class InferdClient:
    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout_s: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        # Never use a proxy: the endpoint is local, and nothing may leave the network.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for attempt in range(8):
            req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method="POST")
            try:
                with self._opener.open(req, timeout=self.timeout_s) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code == 503 and attempt < 7:  # busy or still loading
                    time.sleep(float(e.headers.get("Retry-After", "1") or 1))
                    continue
                raise RuntimeError(f"{path}: HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None
        raise RuntimeError(f"{path}: still busy after retries")

    def health(self) -> dict:
        req = urllib.request.Request(self.base_url + "/health")
        with self._opener.open(req, timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))

    def models(self) -> List[dict]:
        req = urllib.request.Request(self.base_url + "/v1/models")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        with self._opener.open(req, timeout=10) as r:
            return json.loads(r.read().decode("utf-8")).get("data", [])

    def infill(self, prefix: str, suffix: str, extra: Sequence[Dict[str, str]] = (), filename: str = "",
               n_predict: int = 64, stop: Sequence[str] = (), seed: int = 0) -> Dict:
        body = {"input_prefix": prefix, "input_suffix": suffix, "input_extra": list(extra), "filename": filename,
                "n_predict": n_predict, "temperature": 0, "seed": seed, "stream": False, "cache_prompt": True}
        if stop:
            body["stop"] = list(stop)
        return self._post("/infill", body)


def run_parallel(fn: Callable, items: Sequence, workers: int, progress: Optional[Callable[[int, int], None]] = None) -> List:
    """fn over items with a thread pool, results in item order."""
    out: List = [None] * len(items)
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = {ex.submit(fn, it): n for n, it in enumerate(items)}
        for fut in as_completed(futures):
            out[futures[fut]] = fut.result()
            done += 1
            if progress:
                progress(done, len(items))
    return out
