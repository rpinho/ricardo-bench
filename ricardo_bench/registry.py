"""Canonical model roster, alias normalization, and benchmark registry."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
CONFIG_DIR = REPO_ROOT / "config"
DATA_DIR = REPO_ROOT / "data"
CARDS_DIR = REPO_ROOT / "cards"


def get_workspace_root() -> Path:
    """Return the parent directory holding sibling benchmark repositories."""
    env_root = os.environ.get("RICARDO_BENCH_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return REPO_ROOT.parent


def load_canonical_models() -> dict[str, Any]:
    with (CONFIG_DIR / "canonical_models.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_benchmark_registry() -> dict[str, Any]:
    with (CONFIG_DIR / "benchmarks.json").open("r", encoding="utf-8") as f:
        return json.load(f)


# Explicit, deterministic alias map from legacy/slug names to canonical names.
EXPLICIT_ALIASES: dict[str, str] = {
    # Coital-bench slugs
    "claude-opus-5-6": "Claude Opus 5.6",
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-opus-5": "Claude Opus 5",
    "claude-opus-4-8": "Claude Opus 4.8",
    "claude-opus-4-6": "Claude Opus 4.6",
    "claude-fable-5-2": "Claude Fable 5.2",
    "claude-fable-5-1": "Claude Fable 5.1",
    "claude-sonnet-5-6": "Claude Sonnet 5.6",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-sonnet-5": "Claude Sonnet 5",
    "claude-haiku": "Claude Haiku 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "claude-haiku-4-5": "Claude Haiku 4.5",
    "gpt-6.3-astra": "GPT-6.3 Astra",
    "gpt-6.2-astra": "GPT-6.2 Astra",
    "gpt-6.2-sol": "GPT-6.2 Sol",
    "gpt-6.1-sol": "GPT-6.1 Sol",
    "gpt-6.1-terra": "GPT-6.1 Terra",
    "gpt-6-luna": "GPT-6 Luna",
    "gemini-carbon": "Gemini 4 Carbon",
    "gemini-4-carbon": "Gemini 4 Carbon",
    "gemini-neon": "Gemini 4 Neon",
    "gemini-4-neon": "Gemini 4 Neon",
    "gemini-4-argon": "Gemini 4 Argon",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "grok-4.7": "Grok 4.7",
    "grok-4.6": "Grok 4.6",
    "grok-4.5": "Grok 4.5",
    "llama-4-maverick": "Llama 4 Maverick",
    "llama-4-scout": "Llama 4 Scout",
    "meta-muse-wonder": "Meta Muse Wonder",
    "muse-wonder": "Meta Muse Wonder",
    "qwen4-max": "Qwen4-Max",
    "deepseek-v4-pro": "DeepSeek V4 Pro",
    "deepseek-v4.1": "DeepSeek V4.1 Flash",
    "deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
    "kimi-k3.1-pro": "Kimi K3.1 Pro",
    "kimi-k3.2-flash": "Kimi K3.2 Flash",
    "glm-5.4": "GLM-5.4",
    # Display-name variants across sub-benchmarks
    "Mistral Large 4.0": "Mistral Large 4",
    "Cohere Command A+": "Command A+",
    "GPT-4o (Nov 2024)": "GPT-4o",
}

# Top 20 flagship / most-recognized canonical models for priority backfill tracking.
TOP_20_FAMOUS_MODELS: list[str] = [
    "Claude Opus 5.6",
    "Claude Fable 5.2",
    "Claude Sonnet 5.6",
    "Claude Opus 5.5",
    "GPT-6.3 Astra",
    "GPT-6.2 Astra",
    "GPT-6.2 Sol",
    "GPT-4o",
    "GPT-4.1",
    "Gemini 4 Carbon",
    "Gemini 4 Neon",
    "Gemini 3.8 Flash",
    "Gemini 2.5 Pro",
    "Grok 4.7",
    "Grok 4.6",
    "DeepSeek V4 Pro",
    "DeepSeek V4.1 Flash",
    "Kimi K3.1 Pro",
    "Qwen 3.8 Max Prime",
    "GLM-5.4",
]


def build_normalizer(canonical_models: list[dict[str, Any]]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for m in canonical_models:
        name = m["name"]
        lookup[name] = name
        lookup[name.lower()] = name
        mid = m.get("model_id", "")
        if mid:
            lookup[mid] = name
            lookup[mid.lower()] = name
            if "/" in mid:
                short = mid.split("/", 1)[1]
                lookup[short] = name
                lookup[short.lower()] = name
    for alias, target in EXPLICIT_ALIASES.items():
        lookup[alias] = target
        lookup[alias.lower()] = target
    return lookup


def normalize_model_name(raw: str, lookup: dict[str, str]) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    if s in lookup:
        return lookup[s]
    if s.lower() in lookup:
        return lookup[s.lower()]
    return None
