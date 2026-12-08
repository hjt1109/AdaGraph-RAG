import json
import re

import requests


class LLMClient:
    def __init__(self, base_url, api_key, model, timeout=180, temperature=0.1):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.temperature = temperature

    def chat(self, system, user, max_tokens=512):
        if self.base_url.endswith("/api"):
            response = requests.post(
                f"{self.base_url}/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "stream": False,
                    "options": {"temperature": self.temperature, "num_predict": max_tokens},
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            return response.json().get("message", {}).get("content", "").strip()
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": self.temperature,
                "max_tokens": max_tokens,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()

    def json_chat(self, system, user, fallback, max_tokens=512):
        try:
            text = self.chat(system, user, max_tokens=max_tokens)
            return parse_json(text) or fallback
        except Exception:
            return fallback


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None
