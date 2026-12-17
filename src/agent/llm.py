"""
llm.py
──────
Unified LLM service layer per spec 4.4.1: provider abstraction (aistudio,
openrouter, nim), temperature 0, Pydantic-schema structured output with
prompt-embedded JSON skeleton, markdown-fence stripping, JSON-null -> {}
normalization, and normalized usage records with fallback metadata.

Embeddings reuse the project NIM endpoint (nvidia/nemotron-3.5-embed-8b)
with input_type="query" for retrieval.

Usage record example:
{
  "prompt_tokens": 26523, "completion_tokens": 3262, "total_tokens": 29785,
  "provider": "nim", "model": "...", "raw_response_preview": "{...",
  "fallback_attempts": [{"provider": ..., "model": ...}], "fallback_errors": []
}
"""

import os
import re
import json
import time
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

import requests
from pydantic import BaseModel

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
KEYS_FILE = BASE_DIR / "env" / "nim.txt"

NIM_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NIM_EMBED_URL = "https://integrate.api.nvidia.com/v1/embeddings"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
AISTUDIO_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

EMBED_MODEL = "nvidia/nemotron-3.5-embed-8b"
REQUEST_TIMEOUT = int(os.environ.get("LLM_REQUEST_TIMEOUT", "90"))
EMBED_TIMEOUT = 120

# (provider, model) attempts executed in order; first success wins.
DEFAULT_CHAIN: List[Tuple[str, str]] = [
    ("openrouter", "google/gemma-4-31b-it:free"),
    ("aistudio", "gemma-4-31b-it"),
    ("openrouter", "google/gemma-4-31b-it:paid"),
    ("nim", "nvidia/nemotron-3.5-super-vl-120b-a12b"),
    ("nim", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"),
]

_aistudio_client = None
_nim_keys_cache: Optional[List[str]] = None


class LLMError(RuntimeError):
    def __init__(self, message: str, attempts: Optional[List[dict]] = None):
        super().__init__(message)
        self.attempts = attempts or []


def load_nim_keys() -> List[str]:
    global _nim_keys_cache
    if _nim_keys_cache is None:
        if KEYS_FILE.exists():
            with open(KEYS_FILE, encoding="utf-8") as f:
                _nim_keys_cache = [ln.strip() for ln in f if ln.strip()]
        else:
            _nim_keys_cache = []
    return _nim_keys_cache


def _api_key(provider: str) -> Optional[str]:
    if provider == "aistudio":
        return os.environ.get("GOOGLE_API_KEY")
    if provider == "openrouter":
        return os.environ.get("OPENROUTER_API_KEY")
    if provider == "nim":
        keys = load_nim_keys()
        return keys[0] if keys else None
    raise ValueError(f"Unknown provider: {provider}")


# ── schema -> prompt skeleton ────────────────────────────────────────────

def schema_skeleton(model: Type[BaseModel]) -> dict:
    """Convert a Pydantic model into a prompt-oriented JSON skeleton with
    field descriptions (no raw Python annotations exposed to the model)."""
    root = model.model_json_schema()
    defs = root.get("$defs", {})

    def resolve(node: dict) -> Any:
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            return resolve(defs.get(name, {}))
        if "anyOf" in node:
            opts = [o for o in node["anyOf"] if o.get("type") != "null"]
            if not opts:
                return "null"
            inner = resolve(opts[0])
            nullable = len(opts) < len(node["anyOf"])
            if isinstance(inner, str) and nullable:
                return inner + "|null"
            if nullable:
                return {"one_of": inner, "or": "null"}
            return inner
        t = node.get("type")
        if t == "object" or "properties" in node:
            out = {}
            for k, v in node.get("properties", {}).items():
                val = resolve(v)
                if v.get("description"):
                    # scalars: inline the description — wrapping in an object
                    # makes models echo {"schema": ...} back as the value
                    val = (f"{val} ({v['description']})" if isinstance(val, str)
                           else {"schema": val, "description": v["description"]})
                out[k] = val
            return out
        if t == "array":
            return [resolve(node.get("items", {}))]
        if "enum" in node:
            return "|".join(map(str, node["enum"]))
        if t:
            return t
        return "string"

    return resolve({"properties": root.get("properties", {}), "type": "object"})


# ── response parsing / validation ────────────────────────────────────────

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_and_validate(content: str, schema: Type[BaseModel]) -> BaseModel:
    text = _FENCE_RE.sub("", content.strip())
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in response: {content[:200]!r}")
    obj, _end = json.JSONDecoder().raw_decode(text[start:])
    if obj is None:  # spec: JSON null -> empty object
        obj = {}
    return schema.model_validate(obj)


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# ── provider transports ──────────────────────────────────────────────────

def _call_chat(provider: str, model: str, system: str, user: str) -> Tuple[str, dict]:
    """Return (content, usage_dict) from one provider call at temperature 0."""
    key = _api_key(provider)
    if not key and provider != "aistudio":
        raise RuntimeError(f"No credentials for provider {provider}")
    if provider == "aistudio" and not key:
        raise RuntimeError("GOOGLE_API_KEY not set for aistudio")

    prompt = f"{system}\n\n{user}" if system else user

    if provider in ("openrouter", "nim"):
        url = OPENROUTER_URL if provider == "openrouter" else NIM_CHAT_URL
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": int(os.environ.get("LLM_MAX_TOKENS", "16384")),
        }
        if provider == "nim":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"},
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        return content, {
            "prompt_tokens": usage.get("prompt_tokens") or _approx_tokens(prompt),
            "completion_tokens": usage.get("completion_tokens") or _approx_tokens(content),
            "total_tokens": usage.get("total_tokens") or _approx_tokens(prompt) + _approx_tokens(content),
        }

    if provider == "aistudio":
        global _aistudio_client
        try:
            from google import genai  # lazy; optional dependency
        except ImportError:
            resp = requests.post(
                AISTUDIO_URL.format(model=model),
                headers={"x-goog-api-key": key},
                json={"contents": [{"parts": [{"text": prompt}]}],
                      "generationConfig": {"temperature": 0.0}},
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["candidates"][0]["content"]["parts"][0]["text"]
            mu = data.get("usageMetadata", {})
            return content, {
                "prompt_tokens": mu.get("promptTokenCount", _approx_tokens(prompt)),
                "completion_tokens": mu.get("candidatesTokenCount", _approx_tokens(content)),
                "total_tokens": mu.get("totalTokenCount", 0),
            }
        if _aistudio_client is None:
            _aistudio_client = genai.Client(api_key=key)
        from google.genai import types as genai_types
        r = _aistudio_client.models.generate_content(
            model=model, contents=prompt,
            config=genai_types.GenerateContentConfig(temperature=0.0),
        )
        content = r.text or ""
        mu = getattr(r, "usage_metadata", None)
        return content, {
            "prompt_tokens": getattr(mu, "prompt_token_count", None) or _approx_tokens(prompt),
            "completion_tokens": getattr(mu, "candidates_token_count", None) or _approx_tokens(content),
            "total_tokens": getattr(mu, "total_token_count", 0),
        }

    raise ValueError(f"Unknown provider: {provider}")


# ── public API ───────────────────────────────────────────────────────────

def ask_json(
    system: str,
    user: str,
    schema: Type[BaseModel],
    chain: Optional[List[Tuple[str, str]]] = None,
    retries_per_provider: int = 2,
) -> Tuple[BaseModel, dict]:
    """Run the prompt chain until a schema-validated object is produced.

    Returns (validated_object, usage_record). Raises LLMError if every
    attempt across the whole chain fails.
    """
    attempts: List[dict] = []
    errors: List[str] = []
    for provider, model in chain or DEFAULT_CHAIN:
        attempts.append({"provider": provider, "model": model})
        for retry in range(retries_per_provider):
            try:
                content, usage = _call_chat(provider, model, system, user)
                obj = parse_and_validate(content, schema)
                record = {
                    **usage,
                    "provider": provider,
                    "model": model,
                    "raw_response_preview": content[:160],
                    "fallback_attempts": attempts,
                    "fallback_errors": errors,
                }
                return obj, record
            except Exception as e:  # schema invalid, transport error, etc.
                errors.append(f"{provider}/{model}: {e}")
                logger.warning("LLM attempt failed (%s/%s): %s", provider, model, e)
                if retry < retries_per_provider - 1:
                    time.sleep(2 * (retry + 1))
    raise LLMError(f"All LLM attempts failed. Errors: {errors[-3:]}", attempts=attempts)


def embed_query(text: str) -> List[float]:
    """Embed a retrieval query with the project NIM embed model (input_type=query)."""
    keys = load_nim_keys()
    if not keys:
        raise RuntimeError(f"No NIM keys found in {KEYS_FILE}")
    last_err: Optional[Exception] = None
    for attempt in range(4):
        try:
            resp = requests.post(
                NIM_EMBED_URL,
                headers={"Authorization": f"Bearer {keys[attempt % len(keys)]}",
                         "Content-Type": "application/json", "Accept": "application/json"},
                json={"model": EMBED_MODEL, "input": [text], "input_type": "query",
                      "encoding_format": "float", "truncate": "END"},
                timeout=EMBED_TIMEOUT,
            )
            if resp.status_code == 429:
                time.sleep(3 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()["data"][0]["embedding"]
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Query embedding failed: {last_err}")
