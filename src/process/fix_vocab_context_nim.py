#!/usr/bin/env python
"""
fix_vocab_context_nim.py
────────────────────────
Fix vocab_filtered.txt words using NIM, with sentence context.

For each word:
  - Look up a context sentence from vocab_context.json (proper Vietnamese use)
  - If no context, use the word alone
Batch 20 words per NIM request. Output: original word - fixed.

Output: work_dir/fix_vocab/vocab_context_fixes.txt
"""

import os
import json
import time
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = BASE_DIR / "work_dir"

VOCAB_FILTERED = WORK_DIR / "vocab_filtered.txt"
CONTEXT_FILE = WORK_DIR / "vocab_context.json"
FIX_DIR = WORK_DIR / "fix_vocab"
OUTPUT_FILE = FIX_DIR / "vocab_context_fixes.txt"

KEYS_FILE = BASE_DIR / "env" / "nim.txt"

INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
MAX_WORKERS = 5
BATCH_SIZE = 20
MAX_TOKENS = 4096

FIX_DIR.mkdir(parents=True, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# KEY MANAGER
# ──────────────────────────────────────────────────────────────────────────────

class KeyManager:
    def __init__(self, keys):
        if not keys:
            raise ValueError("No API keys provided")
        self._keys = list(keys)
        self._lock = threading.Lock()
        self._index = 0

    def next_key(self):
        with self._lock:
            key = self._keys[self._index % len(self._keys)]
            self._index += 1
            return key


def load_keys():
    if not KEYS_FILE.exists():
        raise FileNotFoundError(f"Keys file not found: {KEYS_FILE}")
    with open(KEYS_FILE, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


# ──────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ──────────────────────────────────────────────────────────────────────────────

def load_filtered_vocab() -> list[str]:
    """Load words from vocab_filtered.txt (first column)."""
    words = []
    with open(VOCAB_FILTERED, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            word = line.split("\t")[0].strip()
            if word:
                words.append(word)
    return words


def load_context() -> dict:
    """Load word -> context sentences."""
    if not CONTEXT_FILE.exists():
        return {}
    with open(CONTEXT_FILE, encoding="utf-8") as f:
        return json.load(f)


def pick_context(word: str, context: dict) -> str:
    """Pick the first context sentence for a word, or empty if none."""
    entries = context.get(word)
    if not entries:
        return ""
    return entries[0]["sentence"]


# ──────────────────────────────────────────────────────────────────────────────
# NIM API
# ──────────────────────────────────────────────────────────────────────────────

def build_prompt(items: list[tuple[str, str]]) -> str:
    """Build prompt. items = [(word, context_sentence), ...]."""
    lines = []
    for i, (word, ctx) in enumerate(items):
        if ctx:
            lines.append(f"{i+1}. Từ: {word} | Ngữ cảnh: {ctx}")
        else:
            lines.append(f"{i+1}. Từ: {word} | (không có ngữ cảnh)")
    body = "\n".join(lines)
    return f"""Bạn là chuyên gia sửa lỗi OCR cho tiếng Việt. Dưới đây là {len(items)} từ vựng có thể bị lỗi OCR, kèm ngữ cảnh (nếu có). Hãy sửa từng từ thành từ tiếng Việt đúng chính tả nhất.

{body}

Yêu cầu:
- Chỉ trả về JSON array chứa các string theo format "từ_gốc: từ_đã_sửa"
- Dùng ngữ cảnh để xác định từ đúng; nếu không có ngữ cảnh và không chắc chắn, để "từ_đã_sửa" = "từ_gốc"
- Giữ nguyên thứ tự, đủ {len(items)} phần tử
- Không thêm giải thích

Ví dụ: ["quy3t: quyết", "nhan: nhân", "xyz: xyz"]"""


def call_nim(items, key):
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": build_prompt(items)}],
        "temperature": 0.1,
        "max_tokens": MAX_TOKENS,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": False}
    }
    resp = requests.post(INVOKE_URL, headers=headers, json=payload, timeout=180)
    resp.raise_for_status()
    result = resp.json()
    return result["choices"][0]["message"]["content"]


def parse_response(content, batch):
    """Parse response. batch = [(word, ctx), ...]. Return [(word, fixed), ...]."""
    words = [w for w, _ in batch]
    try:
        start = content.find('[')
        end = content.rfind(']') + 1
        if start == -1 or end == 0:
            return [(w, w) for w in words]
        data = json.loads(content[start:end])
        results = []
        for item in data:
            if isinstance(item, str) and ':' in item:
                orig, fixed = item.split(':', 1)
                orig = orig.strip()
                fixed = fixed.strip()
                if orig in words:
                    results.append((orig, fixed if fixed else orig))
        for w in words:
            if not any(r[0] == w for r in results):
                results.append((w, w))
        return results[:len(words)]
    except Exception:
        return [(w, w) for w in words]


def process_batch(items, key_manager):
    key = key_manager.next_key()
    for attempt in range(3):
        try:
            content = call_nim(items, key)
            return parse_response(content, items)
        except Exception:
            time.sleep(2)
    return [(w, w) for w, _ in items]


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    key_manager = KeyManager(load_keys())

    words = load_filtered_vocab()
    context = load_context()
    print(f"Loaded {len(words)} filtered vocab words, {len(context)} with context")

    # Build batches of (word, context)
    batches = []
    for i in range(0, len(words), BATCH_SIZE):
        chunk = words[i:i + BATCH_SIZE]
        batches.append([(w, pick_context(w, context)) for w in chunk])

    print(f"Processing {len(batches)} batches of up to {BATCH_SIZE} words...")

    all_fixes = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_batch, b, key_manager) for b in batches]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Fixing"):
            all_fixes.extend(fut.result())

    # Write results (original - fixed)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for orig, fixed in all_fixes:
            f.write(f"{orig} - {fixed}\n")

    changed = sum(1 for o, fx in all_fixes if o != fx)
    print(f"\nDone. {changed} changed out of {len(all_fixes)} words")
    print(f"Saved -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()