"""DeepSeek transport; credentials are loaded separately from experiment config."""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


def load_key(env_file: Path | None = None) -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key and env_file and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == "DEEPSEEK_API_KEY":
                key = value.strip().strip("\"'")
                break
    if not key or "\n" in key or "\r" in key:
        raise ValueError("Configure DEEPSEEK_API_KEY in the environment or local .env file")
    return key


class DeepSeekProvider:
    def __init__(self, config: dict, env_file: Path | None = None):
        self.base_url = config.get("base_url", "https://api.deepseek.com").rstrip("/")
        url = urlparse(self.base_url)
        if url.scheme != "https" or url.netloc != "api.deepseek.com" or url.path not in {"", "/v1"} or url.query or url.fragment:
            raise ValueError("DeepSeek credentials may only be sent to the official HTTPS API")
        self.model = config.get("model", "deepseek-v4-flash")
        self.timeout = config.get("timeout", 60)
        self.max_tokens = config.get("max_tokens", 4096)
        self.thinking = config.get("thinking", "disabled")
        self.temperature = config.get("temperature", 0)
        if self.thinking not in {"enabled", "disabled"}:
            raise ValueError("thinking must be enabled or disabled")
        if not isinstance(self.max_tokens, int) or not 1 <= self.max_tokens <= 393216 or self.timeout <= 0:
            raise ValueError("invalid token limit or timeout")
        self._key = load_key(env_file)

    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(self.base_url + path, data=data, headers={
            "Authorization": "Bearer " + self._key, "Content-Type": "application/json"})

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        try:
            opener = urllib.request.build_opener(NoRedirect)
            with opener.open(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            explanations = {401: "authentication failed; check or rotate key", 402: "insufficient balance",
                            429: "rate limit exceeded", 400: "invalid request or unsupported model"}
            raise RuntimeError(f"DeepSeek HTTP {exc.code}: {explanations.get(exc.code, 'request failed')}") from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise RuntimeError("DeepSeek connection failed or timed out; no automatic retry") from None
        except (ValueError, UnicodeError):
            raise RuntimeError("DeepSeek returned an invalid JSON envelope") from None
        if not isinstance(result, dict):
            raise RuntimeError("DeepSeek returned a non-object envelope")
        return result

    def check_connection(self) -> dict:
        result = self._request("/models")
        return {"authenticated": True, "requested_model": self.model,
                "listed_models": [m["id"] for m in result.get("data", []) if isinstance(m, dict) and "id" in m],
                "scope": "model-list request only; no text generation performed"}

    def call(self, request: dict) -> dict:
        public = {key: value for key, value in request.items() if key != "instructions"}
        payload = {"model": self.model, "messages": [
            {"role": "system", "content": request.get("instructions", "Return one JSON object.")},
            {"role": "user", "content": json.dumps(public, ensure_ascii=False)}],
            "response_format": {"type": "json_object"}, "stream": False,
            "max_tokens": self.max_tokens, "thinking": {"type": self.thinking}}
        if self.thinking == "disabled":
            payload["temperature"] = self.temperature
        result = self._request("/chat/completions", payload)
        try:
            choice = result["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise RuntimeError("DeepSeek output was truncated or did not finish normally; result not scored")
            content = choice["message"]["content"]
            answer = json.loads(content)
            if not isinstance(answer, dict):
                raise ValueError("object required")
        except (KeyError, IndexError, TypeError, ValueError):
            raise RuntimeError("DeepSeek output does not contain a valid JSON object") from None
        # Do not copy reasoning_content or trust model-written token accounting.
        usage = result.get("usage") or {}
        answer["usage"] = {"input_tokens": usage.get("prompt_tokens"),
                           "output_tokens": usage.get("completion_tokens"),
                           "cached_input_tokens": usage.get("prompt_cache_hit_tokens")}
        answer["model_version"] = result.get("model", self.model)
        answer["requested_model"] = self.model
        answer["request_id"] = result.get("id")
        return answer
