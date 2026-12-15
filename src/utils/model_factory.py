# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.

"""LLM model factory — creates the right model based on environment config.

The provider is chosen by ``LLM_PROVIDER`` (``bedrock``, ``ollama`` or
``openai``). When unset it is auto-detected for backward compatibility:
- If ``OLLAMA_MODEL`` is set → Ollama
- Otherwise → AWS Bedrock (backward-compatible default)

All provider-specific imports are lazy so that missing dependencies (e.g.
``boto3`` when using Ollama) never cause import-time failures.
"""

from __future__ import annotations

import os
from typing import Literal

from utils.logging_helpers import get_logger, log_info_event

logger = get_logger(__name__)

# Fallback Bedrock model when env vars are not set.
_DEFAULT_BEDROCK_MODEL_ID = "us.anthropic.claude-sonnet-4-20250514-v1:0"


_PROVIDERS = ("bedrock", "ollama", "openai")


def get_provider() -> Literal["ollama", "bedrock", "openai"]:
    """Return the active LLM provider name.

    ``LLM_PROVIDER`` wins when set; otherwise ``OLLAMA_MODEL`` selects Ollama
    and Bedrock is the default.
    """
    explicit = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    if explicit:
        if explicit not in _PROVIDERS:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{explicit}'. "
                f"Supported values: {', '.join(_PROVIDERS)}"
            )
        return explicit  # type: ignore[return-value]
    return "ollama" if os.getenv("OLLAMA_MODEL") else "bedrock"


def create_model(*, tier: str = "default"):
    """Create an LLM model instance for the active provider.

    Args:
        tier: ``"default"`` for the primary model or ``"small"`` for a
            cheaper / smaller model (used by user_behavior_analysis_agent).

    Returns:
        A Strands-compatible model (``BedrockModel``, ``OllamaModel`` or ``OpenAIModel``).
    """
    provider = get_provider()

    if provider == "ollama":
        from strands.models.ollama import OllamaModel

        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        if tier == "small":
            model_id = os.getenv("OLLAMA_SMALL_MODEL") or os.getenv("OLLAMA_MODEL")
        else:
            model_id = os.getenv("OLLAMA_MODEL")

        logger.debug(
            "Creating OllamaModel (tier=%s, model=%s, host=%s)",
            tier,
            model_id,
            host,
        )
        return OllamaModel(host=host, model_id=model_id)

    if provider == "openai":
        from strands.models.openai import OpenAIModel

        base_url = os.getenv("OPENAI_BASE_URL")
        model_id = (
            (os.getenv("OPENAI_SMALL_MODEL") or os.getenv("OPENAI_MODEL"))
            if tier == "small"
            else os.getenv("OPENAI_MODEL")
        )
        api_key = os.getenv("OPENAI_API_KEY")

        missing = [
            name
            for name, value in (
                ("OPENAI_BASE_URL", base_url),
                ("OPENAI_MODEL", model_id),
                ("OPENAI_API_KEY", api_key),
            )
            if not value
        ]
        if missing:
            raise ValueError("LLM_PROVIDER=openai requires: " + ", ".join(missing))

        client_args: dict = {"base_url": base_url, "api_key": api_key}

        log_info_event(
            logger,
            f"Creating OpenAIModel (tier={tier}, model={model_id}, "
            f"base_url={base_url})",
            "model_factory.openai",
            tier=tier,
            model_id=model_id,
            base_url=base_url,
        )
        return OpenAIModel(client_args=client_args, model_id=model_id)

    # Default: Bedrock
    import boto3
    from strands.models.bedrock import BedrockModel

    if tier == "small":
        model_id = (
            os.getenv("BEDROCK_SMALL_MODEL")
            or os.getenv("BEDROCK_HAIKU_INFERENCE_PROFILE_ARN")
            or os.getenv("BEDROCK_MODEL")
            or os.getenv("BEDROCK_INFERENCE_PROFILE_ARN")
            or _DEFAULT_BEDROCK_MODEL_ID
        )
    else:
        model_id = (
            os.getenv("BEDROCK_MODEL")
            or os.getenv("BEDROCK_INFERENCE_PROFILE_ARN")
            or _DEFAULT_BEDROCK_MODEL_ID
        )

    # Optional temperature override via LLM_TEMPERATURE. Unset leaves Bedrock's
    # default sampling.
    _temp_env = os.getenv("LLM_TEMPERATURE")
    extra: dict = {}
    if _temp_env is not None:
        try:
            extra["temperature"] = float(_temp_env)
        except ValueError:
            pass

    log_info_event(
        logger,
        f"Creating BedrockModel (tier={tier}, model={model_id})",
        "model_factory.bedrock",
        tier=tier,
        model_id=model_id,
    )
    return BedrockModel(
        model_id=model_id,
        boto_session=boto3.Session(),
        streaming=True,
        **extra,
    )
