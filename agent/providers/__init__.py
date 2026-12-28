from __future__ import annotations

from agent.providers.base import Message, ModelResponse, Provider


def build_provider(name: str, model: str, api_key: str, **kwargs) -> Provider:
    if name == "anthropic":
        from agent.providers.anthropic import AnthropicProvider
        cls = AnthropicProvider
    elif name == "openai":
        from agent.providers.openai import OpenAIProvider
        cls = OpenAIProvider
    elif name == "openrouter":
        from agent.providers.openrouter import OpenRouterProvider
        cls = OpenRouterProvider
    else:
        raise ValueError("Unknown provider. Options: ['anthropic', 'openai', 'openrouter']")
    return cls(model=model, api_key=api_key, **kwargs)


__all__ = ["Provider", "Message", "ModelResponse", "build_provider"]
