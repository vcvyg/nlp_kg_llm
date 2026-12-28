"""Opt-in hosted models. No secrets, URLs or headers come from the browser."""

import json
import os
import re
from dataclasses import dataclass
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

# 两家共享任务与提示词。领域词表、法条和标准答案均不属于服务适配器。
# 只允许固定官方地址，避免把凭据发给旧版配置里的自定义网关。
PROVIDERS = {"siliconflow": "Qwen/Qwen3-8B", "openai": "gpt-4.1-mini"}
_ENDPOINTS = {
    "siliconflow": "https://api.siliconflow.cn/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
}


class CloudError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None


def _count(value):
    return value if type(value) is int and value >= 0 else None


class CloudModel:
    def __init__(self, provider: str, model: str | None = None):
        if provider not in PROVIDERS:
            raise ValueError("未知模型服务")
        self.provider = provider
        prefix = provider.upper()
        # 2.0 已使用 OPENAI_MODEL 等变量。3.0 单独选模型，避免旧值覆盖实验设置。
        model_var = "GRAPHMIND_" + prefix + "_MODEL"
        self.model = model or os.getenv(model_var) or PROVIDERS[provider]
        self._key = os.getenv(prefix + "_API_KEY", "").strip()
        if not self._key or not re.fullmatch(r"[!-~]+", self._key):
            raise ValueError(f"请配置 {prefix}_API_KEY")
        if (
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}", self.model)
            or self.model.startswith("sk-")
            or self.model == self._key
        ):
            raise ValueError(f"请检查 {model_var}")
        self._http = build_opener(_NoRedirect())

    def chat(self, messages):
        return self.complete(messages, max_tokens=16).text

    def complete(self, messages, *, max_tokens=64):
        if not 1 <= max_tokens <= 256:
            raise ValueError("无效的输出长度")
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": 0,
        }
        # Qwen3 关闭思考输出，让两家都只需返回短编号。失败不重试、不切换计费方。
        if self.provider == "siliconflow":
            payload.update(max_tokens=max_tokens, enable_thinking=False)
        else:
            payload.update(max_completion_tokens=max_tokens, store=False)
        request = Request(
            _ENDPOINTS[self.provider],
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        request.add_unredirected_header("Authorization", "Bearer " + self._key)
        try:
            with self._http.open(request, timeout=25) as response:
                raw = response.read(65537)
        except HTTPError as exc:
            exc.close()
            raise CloudError(f"http_{exc.code}") from None
        except (OSError, HTTPException, ValueError):
            raise CloudError("transport") from None
        if len(raw) > 65536:
            raise CloudError("oversize")
        try:
            result = json.loads(raw)
            choice = result["choices"][0]
            message = choice["message"]
            if (
                choice["finish_reason"] != "stop"
                or message.get("refusal")
                or message.get("tool_calls")
            ):
                raise CloudError("incomplete")
            content = message["content"]
            if not isinstance(content, str) or not content.strip():
                raise CloudError("empty")
            usage = result.get("usage") or {}
            actual = result.get("model", self.model)
            if (
                not isinstance(actual, str)
                or not re.fullmatch(r"[a-zA-Z0-9._:/-]{1,128}", actual)
                or actual.startswith("sk-")
                or self._key in actual
            ):
                raise CloudError("model_id")
            return Completion(
                content.strip(),
                actual,
                _count(usage.get("prompt_tokens")),
                _count(usage.get("completion_tokens")),
            )
        except (
            ValueError,
            KeyError,
            AttributeError,
            TypeError,
            IndexError,
            RecursionError,
        ):
            raise CloudError("malformed") from None
