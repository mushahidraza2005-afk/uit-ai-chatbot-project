"""LLM & Embedding Provider Abstraction.

Supports Groq, OpenAI and Google Gemini APIs via environment variables, plus a
deterministic local fallback when no API key is configured so all LangGraph
agents, RAG retrieval, and structured workflows remain fully functional offline.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.agents.context import normalize_conversation_history
from app.core.config import get_settings

logger = logging.getLogger(__name__)


class LLMProvidersUnavailable(RuntimeError):
    pass

# Approximate pricing per 1K tokens (USD) for cost monitoring
MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.00015, "output": 0.00060},
    "gpt-4o": {"input": 0.00250, "output": 0.01000},
    "gemini-3.1-flash-lite": {"input": 0.00025, "output": 0.00150},
    "gemini-3.5-flash-lite": {"input": 0.00030, "output": 0.00250},
    "local-tool-orchestrator": {"input": 0.00008, "output": 0.00024},  # Projected API-equivalent cost
}


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.32))


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int, model_name: Optional[str] = None) -> float:
    settings = get_settings()
    if not model_name:
        provider = settings.resolved_llm_provider
        model_name = (
            settings.GROQ_MODEL
            if provider == "groq"
            else settings.OPENAI_MODEL
            if provider == "openai"
            else settings.GEMINI_MODEL
            if provider == "gemini"
            else "local-tool-orchestrator"
        )
    rates = MODEL_PRICING.get(model_name, MODEL_PRICING["local-tool-orchestrator"])
    return round((prompt_tokens / 1000.0) * rates["input"] + (completion_tokens / 1000.0) * rates["output"], 6)


def local_embed_text(text: str, dim: int = 256) -> List[float]:
    """Deterministic normalized hashed bag-of-words + bigram embedding.

    Used whenever an external embedding API is unavailable so semantic search
    and semantic caching still operate with real cosine similarity locally.
    """
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    if not tokens:
        return vec

    stop = {
        "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for",
        "of", "and", "or", "my", "me", "i", "we", "our", "you", "your", "it", "be",
        "this", "that", "with", "from", "by", "as", "do", "does", "can", "please",
    }
    filtered = [t for t in tokens if len(t) > 1 and t not in stop] or tokens
    features: List[tuple[str, float]] = [(t, 1.0) for t in filtered]
    for i in range(len(filtered) - 1):
        features.append((f"{filtered[i]}_{filtered[i+1]}", 0.65))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class LLMResult:
    content: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


class LLMService:
    """Unified interface for chat completion and embeddings."""

    def __init__(self) -> None:
        self.settings = get_settings()

    @property
    def provider(self) -> str:
        return self.settings.resolved_llm_provider

    @property
    def model_name(self) -> str:
        if self.provider == "groq":
            return self.settings.GROQ_MODEL
        if self.provider == "openai":
            return self.settings.OPENAI_MODEL
        if self.provider == "gemini":
            return self.settings.GEMINI_MODEL
        return "local-tool-orchestrator"

    def is_external_llm_configured(self) -> bool:
        return self.provider in ("groq", "openai", "gemini")

    def embed(self, text: str) -> List[float]:
        # Groq currently provides chat completions, not embeddings. Use the
        # deterministic local embedding model to preserve vector compatibility.
        if self.provider == "openai" and self.settings.OPENAI_API_KEY:
            try:
                from openai import OpenAI  # type: ignore

                client = OpenAI(api_key=self.settings.OPENAI_API_KEY)
                resp = client.embeddings.create(
                    model=self.settings.OPENAI_EMBEDDING_MODEL,
                    input=text[:6000],
                )
                return list(resp.data[0].embedding)
            except Exception:
                pass
        return local_embed_text(text)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        fallback_response: str,
        temperature: float = 0.2,
        db: Any = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResult:
        """Try enabled admin-configured providers by priority, then the environment provider."""
        history = normalize_conversation_history(history or [])
        history_text = "\n".join(f"{item['role']}: {item['content']}" for item in history)
        p_tokens = estimate_tokens(f"{system_prompt}\n{history_text}\n{user_prompt}")

        configured = []
        has_admin_config = False
        if db is not None:
            from app.db.models import LLMProviderConfig

            has_admin_config = db.query(LLMProviderConfig.id).first() is not None
            configured = (
                db.query(LLMProviderConfig)
                .filter(LLMProviderConfig.enabled.is_(True))
                .order_by(LLMProviderConfig.priority, LLMProviderConfig.id)
                .all()
            )

        if has_admin_config and not configured:
            raise LLMProvidersUnavailable("No configured AI provider is currently enabled.")

        if configured:
            from app.services.provider_secrets import decrypt_provider_key

            failures = []
            for item in configured:
                try:
                    return self._generate_with_provider(
                        item.provider,
                        item.model,
                        decrypt_provider_key(item.encrypted_api_key),
                        system_prompt,
                        user_prompt,
                        temperature,
                        p_tokens,
                        history,
                    )
                except Exception as exc:
                    logger.warning("LLM provider %s (%s) failed; trying next configured provider: %s", item.name, item.provider, exc)
                    failures.append(f"{item.name}: {type(exc).__name__}")
            raise LLMProvidersUnavailable(
                "All configured AI providers failed: " + "; ".join(failures)
            )

        provider = self.provider
        if provider == "local":
            c_tokens = estimate_tokens(fallback_response)
            return LLMResult(
                content=fallback_response,
                provider="local",
                model="local-tool-orchestrator",
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
                estimated_cost_usd=estimate_cost_usd(p_tokens, c_tokens, "local-tool-orchestrator"),
            )

        api_key = (
            self.settings.resolved_gemini_api_key if provider == "gemini"
            else self.settings.GROQ_API_KEY if provider == "groq"
            else self.settings.OPENAI_API_KEY if provider == "openai"
            else ""
        ).strip()
        if not api_key:
            raise RuntimeError(f"{provider} is selected but its API key is not configured.")
        return self._generate_with_provider(
            provider,
            self.model_name,
            api_key,
            system_prompt,
            user_prompt,
            temperature,
            p_tokens,
            history,
        )

    def _generate_with_provider(
        self,
        provider: str,
        model: str,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        prompt_tokens: int,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> LLMResult:
        history = history or []
        api_key = (api_key or "").strip()
        if not api_key:
            raise RuntimeError(f"{provider} API key is empty.")
        if provider in ("groq", "openai"):
            from openai import OpenAI  # type: ignore

            client = OpenAI(
                api_key=api_key,
                **({"base_url": "https://api.groq.com/openai/v1"} if provider == "groq" else {}),
            )
            response = client.chat.completions.create(
                model=model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    *history,
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = response.choices[0].message.content
            if not text:
                raise RuntimeError(f"{provider} returned an empty completion.")
            usage = getattr(response, "usage", None)
            actual_prompt_tokens = usage.prompt_tokens if usage else prompt_tokens
            completion_tokens = usage.completion_tokens if usage else estimate_tokens(text)
            return LLMResult(
                content=text,
                provider=provider,
                model=model,
                prompt_tokens=actual_prompt_tokens,
                completion_tokens=completion_tokens,
                estimated_cost_usd=estimate_cost_usd(actual_prompt_tokens, completion_tokens, model),
            )
        if provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI  # type: ignore
            from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

            is_gen3_plus = model.lower().startswith(("gemini-3", "gemini-4"))
            model_temperature = 1.0 if is_gen3_plus else temperature
            llm_kwargs: Dict[str, Any] = {
                "model": model,
                "google_api_key": api_key,
                "temperature": model_temperature,
                "timeout": 45,
                "max_retries": 1,
            }
            if is_gen3_plus:
                llm_kwargs["thinking_config"] = {"thinking_level": "MINIMAL"}
            llm = ChatGoogleGenerativeAI(**llm_kwargs)
            messages = [SystemMessage(content=system_prompt)]
            messages.extend(
                AIMessage(content=item["content"])
                if item["role"] == "assistant"
                else HumanMessage(content=item["content"])
                for item in history
            )
            messages.append(HumanMessage(content=user_prompt))
            response = llm.invoke(messages)
            response_content = getattr(response, "content", "")
            text = (
                response_content
                if isinstance(response_content, str)
                else "".join(
                    block.get("text", "")
                    for block in response_content
                    if isinstance(block, dict) and isinstance(block.get("text"), str)
                )
                if isinstance(response_content, list)
                else ""
            )
            if not text:
                raise RuntimeError("Gemini returned an empty completion.")
            completion = text.strip()
            usage = getattr(response, "usage_metadata", None) or {}
            actual_prompt_tokens = usage.get("input_tokens") or prompt_tokens
            completion_tokens = usage.get("output_tokens") or estimate_tokens(completion)
            return LLMResult(
                content=completion,
                provider=provider,
                model=model,
                prompt_tokens=actual_prompt_tokens,
                completion_tokens=completion_tokens,
                estimated_cost_usd=estimate_cost_usd(actual_prompt_tokens, completion_tokens, model),
            )
        raise RuntimeError(f"Unsupported LLM provider: {provider}.")


llm_service = LLMService()
