"""
Model providers the app can use: local models through Ollama, or OpenAI.
"""

import os
from dataclasses import dataclass

from openai import OpenAI


@dataclass
class Provider:
    """
    Everything needed to talk to one model provider.

    Attributes:
        client: API client for this provider.
        chat_model: Model that writes the answers.
        embed_model: Model that creates embeddings.
        dimensions: Length of one embedding vector.
    """

    client: OpenAI
    chat_model: str
    embed_model: str
    dimensions: int


def load_providers() -> dict[str, Provider]:
    """
    Build the available providers. OpenAI is added only if an API key is set.
    """
    local = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    providers = {"local": Provider(local, "qwen3:14b", "bge-m3", 1024)}
    if os.getenv("OPENAI_API_KEY"):
        providers["openai"] = Provider(OpenAI(), "gpt-4.1-mini", "text-embedding-3-small", 1536)
    return providers
