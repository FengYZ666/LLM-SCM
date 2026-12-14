from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI

UsageDict = Dict[str, int]


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    provider_id: str
    client_class: type["BaseJsonChatClient"]
    api_key_envs: tuple[str, ...]
    base_url_envs: tuple[str, ...] = ()
    default_base_url: str | None = None
    supports_temperature: bool = True


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    provider_id: str
    default_model_name: str
    aliases: tuple[str, ...]
    model_name_envs: tuple[str, ...] = ()


def _first_env_value(env_names: tuple[str, ...]) -> str | None:
    for env_name in env_names:
        value = os.getenv(env_name)
        if value:
            return value
    return None


def _usage_to_dict(usage: Any) -> UsageDict:
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }


def _extract_response_payload(response: Any) -> Tuple[str, UsageDict]:
    if isinstance(response, str):
        snippet = response[:500]
        raise RuntimeError(f"non_openai_response: {snippet}")

    choices = getattr(response, "choices", None)
    if not choices:
        snippet = str(response)[:500]
        raise RuntimeError(f"missing_choices_in_response: {snippet}")

    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    return (content or "{}"), _usage_to_dict(getattr(response, "usage", None))


class BaseJsonChatClient:
    provider: str
    model: str
    model_alias: str

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, UsageDict]:
        raise NotImplementedError


class OpenAICompatibleJsonChatClient(BaseJsonChatClient):
    def __init__(
        self,
        provider_spec: ProviderSpec,
        model_alias: str,
        model_name: str,
    ) -> None:
        load_dotenv()
        api_key = _first_env_value(provider_spec.api_key_envs)
        if not api_key:
            env_names = "/".join(provider_spec.api_key_envs)
            raise ValueError(f"{env_names} not found in environment variables")

        self.provider = provider_spec.provider_id
        self.model_alias = model_alias
        self.model = model_name
        self._supports_temperature = provider_spec.supports_temperature

        base_url = _first_env_value(provider_spec.base_url_envs) or provider_spec.default_base_url
        client_kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = OpenAI(**client_kwargs)

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, UsageDict]:
        req: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if max_tokens is not None:
            req["max_tokens"] = max_tokens
        if self._supports_temperature:
            req["temperature"] = temperature

        try:
            response = self.client.chat.completions.create(
                **req,
                response_format={"type": "json_object"},
            )
        except Exception:
            response = self.client.chat.completions.create(**req)

        return _extract_response_payload(response)


# 新增服务商时：先补一个 ProviderSpec，再在需要时补专用 client_class。
PROVIDERS: Dict[str, ProviderSpec] = {
    "thu": ProviderSpec(
        provider_id="thu",
        client_class=OpenAICompatibleJsonChatClient,
        api_key_envs=("THU_API_KEY",),
        base_url_envs=("THU_BASE_URL",),
        default_base_url="https://llmapi.paratera.com/v1",
    ),
    "moonshot": ProviderSpec(
        provider_id="moonshot",
        client_class=OpenAICompatibleJsonChatClient,
        api_key_envs=("MOONSHOT_API_KEY", "KIMI_API_KEY"),
        base_url_envs=("MOONSHOT_BASE_URL", "KIMI_BASE_URL"),
        default_base_url="https://api.moonshot.cn/v1",
        supports_temperature=False,
    ),
    "dashscope": ProviderSpec(
        provider_id="dashscope",
        client_class=OpenAICompatibleJsonChatClient,
        api_key_envs=("DASHSCOPE_API_KEY",),
        base_url_envs=("DASHSCOPE_BASE_URL",),
        default_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    ),
    "openrouter": ProviderSpec(
        provider_id="openrouter",
        client_class=OpenAICompatibleJsonChatClient,
        api_key_envs=("OPENROUTER_API_KEY",),
        base_url_envs=("OPENROUTER_BASE_URL",),
        default_base_url="https://openrouter.ai/api/v1",
    ),
    "deepseek": ProviderSpec(
        provider_id="deepseek",
        client_class=OpenAICompatibleJsonChatClient,
        api_key_envs=("DEEPSEEK_API_KEY",),
        base_url_envs=("DEEPSEEK_BASE_URL",),
        default_base_url="https://api.deepseek.com",
    ),
}


# 新增模型时：只需要补一个 ModelSpec，把 provider_id 指向对应服务商。
MODEL_SPECS: Dict[str, ModelSpec] = {
    "thu_deepseek": ModelSpec(
        model_id="thu_deepseek",
        provider_id="thu",
        default_model_name="DeepSeek-V3.2-Exp",
        aliases=(
            "thu_deepseek",
            "deepseek",
            "thu-deepseek",
            "thu_deepseek_v32",
            "deepseek-v3.2",
            "deepseek-v3.2-exp",
        ),
        model_name_envs=("THU_MODEL",),
    ),
    "thu_minimax": ModelSpec(
        model_id="thu_minimax",
        provider_id="thu",
        default_model_name="MiniMax-M2.5",
        aliases=(
            "thu_minimax",
            "minimax",
            "minimax2.5",
            "minimax-2.5",
            "minimax-m2.5",
            "thu-minimax",
        ),
    ),
    "thu_glm5": ModelSpec(
        model_id="thu_glm5",
        provider_id="thu",
        default_model_name="GLM-5",
        aliases=(
            "thu_glm5",
            "glm5",
            "glm-5",
            "thu-glm5",
        ),
    ),
    "kimi2.6": ModelSpec(
        model_id="kimi2.6",
        provider_id="moonshot",
        default_model_name="kimi-k2.6",
        aliases=(
            "kimi2.6",
            "kimi",
            "kimi-k2.6",
            "kimi_k2.6",
        ),
        model_name_envs=("MOONSHOT_MODEL", "KIMI_MODEL"),
    ),
    "qwen3.5-plus": ModelSpec(
        model_id="qwen3.5-plus",
        provider_id="dashscope",
        default_model_name="qwen3.5-plus",
        aliases=(
            "qwen3.5-plus",
            "qwen-3.5-plus",
            "qwen",
        ),
        model_name_envs=("DASHSCOPE_MODEL",),
    ),
    "google/gemini-3-flash-preview": ModelSpec(
        model_id="google/gemini-3-flash-preview",
        provider_id="openrouter",
        default_model_name="google/gemini-3-flash-preview",
        aliases=(
            "google/gemini-3-flash-preview",
            "gemini-3-flash-preview",
            "gemini3-flash",
            "gemini3-flash-preview",
            "openrouter-gemini3-flash",
        ),
        model_name_envs=("OPENROUTER_MODEL",),
    ),
    "deepseek/deepseek-v4-pro": ModelSpec(
        model_id="deepseek/deepseek-v4-pro",
        provider_id="openrouter",
        default_model_name="deepseek/deepseek-v4-pro",
        aliases=(
            "deepseek/deepseek-v4-pro",
            "openrouter-deepseek-v4-pro",
        ),
    ),
    "minimax/minimax-m2.7": ModelSpec(
        model_id="minimax/minimax-m2.7",
        provider_id="openrouter",
        default_model_name="minimax/minimax-m2.7",
        aliases=(
            "minimax/minimax-m2.7",
            "minimax-m2.7",
            "minimax2.7",
            "openrouter-minimax-m2.7",
        ),
    ),
    "deepseek-v4-pro": ModelSpec(
        model_id="deepseek-v4-pro",
        provider_id="deepseek",
        default_model_name="deepseek-v4-pro",
        aliases=(
            "deepseek-v4-pro",
            "deepseekv4pro",
            "deepseek_v4_pro",
            "official-deepseek-v4-pro",
            "deepseek-official-v4-pro",
        ),
    ),
    "deepseek-v4-flash": ModelSpec(
        model_id="deepseek-v4-flash",
        provider_id="deepseek",
        default_model_name="deepseek-v4-flash",
        aliases=(
            "deepseek-v4-flash",
            "deepseekv4flash",
            "deepseek_v4_flash",
            "v4flash",
            "official-deepseek-v4-flash",
            "deepseek-official-v4-flash",
        ),
    ),
}


SUPPORTED_MODEL_ALIASES = tuple(MODEL_SPECS.keys())

_ALIAS_TO_MODEL_ID: Dict[str, str] = {}
for model_id, spec in MODEL_SPECS.items():
    for alias in spec.aliases:
        normalized_alias = alias.strip().lower()
        existing = _ALIAS_TO_MODEL_ID.get(normalized_alias)
        if existing is not None and existing != model_id:
            raise ValueError(f"duplicate model alias: {alias} -> {existing}, {model_id}")
        _ALIAS_TO_MODEL_ID[normalized_alias] = model_id


def normalize_model_alias(model_alias: str) -> str:
    normalized = _ALIAS_TO_MODEL_ID.get(model_alias.strip().lower())
    if normalized is None:
        supported = ", ".join(SUPPORTED_MODEL_ALIASES)
        raise ValueError(f"unsupported model alias: {model_alias}. supported: {supported}")
    return normalized


def get_model_spec(model_alias: str) -> ModelSpec:
    normalized_alias = normalize_model_alias(model_alias)
    return MODEL_SPECS[normalized_alias]


def resolve_model_name(model_alias: str, model_name: str | None = None) -> str:
    spec = get_model_spec(model_alias)
    return model_name or _first_env_value(spec.model_name_envs) or spec.default_model_name


def create_json_chat_client(model_alias: str, model_name: str | None = None) -> BaseJsonChatClient:
    load_dotenv()
    spec = get_model_spec(model_alias)
    provider_spec = PROVIDERS[spec.provider_id]
    resolved_model_name = resolve_model_name(spec.model_id, model_name=model_name)
    return provider_spec.client_class(
        provider_spec=provider_spec,
        model_alias=spec.model_id,
        model_name=resolved_model_name,
    )
