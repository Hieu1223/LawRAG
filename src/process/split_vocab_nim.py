#!/usr/bin/env python
"""
split_vocab_nim.py
──────────────────
Split vocab_filtered.txt words using NIM.

Each word may be several Vietnamese words merged by OCR (e.g. "nhamt" -> "nha mt").
For each word, NIM returns the properly split form. 20 words per request.
Output: original word - fixed (split).

Output: work_dir/fix_vocab/vocab_split_fixes.txt
"""

import time
import json
import threading
import unicodedata
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = BASE_DIR / "work_dir"

VOCAB_FILTERED = WORK_DIR / "vocab_filtered.txt"
FIX_DIR = WORK_DIR / "fix_vocab"
FIX_FILE = FIX_DIR / "vocab_split_fixes.txt"
KEPT_FILE = FIX_DIR / "vocab_split_kept.txt"
ERROR_FILE = FIX_DIR / "vocab_split_errors.txt"

DATA_DIR = BASE_DIR / "data"
DICT_FILES = ["words.txt", "tudien.txt", "meaningful_words.txt"]
ENGLISH_FILE = DATA_DIR / "english_words.txt"

KEYS_FILE = BASE_DIR / "env" / "nim.txt"

INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
MAX_WORKERS = 5
BATCH_SIZE = 20
MAX_TOKENS = 4096
MIN_SPLIT_LEN = 4  # don't split fragments shorter than this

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


def load_dictionary() -> set:
    """Load Vietnamese dictionary for validating split parts."""
    dictionary = set()
    for dict_file in DICT_FILES:
        path = DATA_DIR / dict_file
        if not path.exists():
            continue
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                w = line.strip().lower()
                if w:
                    dictionary.add(w)
    return dictionary


def load_english() -> set:
    """Load English words set."""
    words = set()
    if ENGLISH_FILE.exists():
        with open(ENGLISH_FILE, encoding="utf-8", errors="ignore") as f:
            for line in f:
                w = line.strip().lower()
                if w:
                    words.add(w)
    return words


def _base_letters(w: str) -> str:
    """Strip diacritics, return lowercase base latin letters."""
    nfkd = unicodedata.normalize("NFD", w)
    return "".join(c for c in nfkd if unicodedata.category(c) != "Mn").lower()


def could_be_vietnamese(w: str, english: set) -> bool:
    """Heuristic: could this word be merged Vietnamese words (worth splitting)?"""
    if len(w) < MIN_SPLIT_LEN:
        return False
    if any(c.isdigit() for c in w):
        return False
    if not all(c.isalpha() for c in w):
        return False
    base = _base_letters(w)
    if len(set(base)) == 1:            # single repeated char: cccc, xxxx
        return False
    if not any(c in "aeiouy" for c in base):  # no vowel -> not Vietnamese
        return False
    if w.lower() in english:           # known English word
        return False
    return True


# ──────────────────────────────────────────────────────────────────────────────
# NIM API
# ──────────────────────────────────────────────────────────────────────────────

def build_prompt(batch: list[str]) -> str:
    """Build prompt. batch = list of words to split."""
    terms = "\n".join(f"{i+1}. {w}" for i, w in enumerate(batch))
    return f"""Mỗi dòng dưới đây là NHIỀU từ tiếng Việt bị dính liền, mất hết dấu cách. Hãy CHÈN DẤU CÁCH để tách thành các từ riêng. Không sửa gì khác.

{terms}

Trả về JSON array các string (từ đã chèn dấu cách), đủ {len(batch)} phần tử, đúng thứ tự. Không thêm gì ngoài array.

Ví dụ đầu vào ["bịcáo", "sửdụng"]:
["bị cáo", "sử dụng"]"""


def call_nim(batch, key):
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": build_prompt(batch)}],
        "temperature": 0.1,
        "max_tokens": MAX_TOKENS,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": False}
    }
    resp = requests.post(INVOKE_URL, headers=headers, json=payload, timeout=180)
    resp.raise_for_status()
    result = resp.json()
    return result["choices"][0]["message"]["content"]


def parse_response(content, batch, dictionary):
    """Parse response. batch = [word, ...]. Return [(word, fixed, status), ...].

    status: 'fixed' (split ok, all parts valid Vietnamese), 'kept' (model returned
    same), 'rejected' (model changed characters OR split parts aren't valid words).
    """
    def all_parts_valid(fixed: str) -> bool:
        parts = fixed.split()
        if len(parts) <= 1:
            return True
        return all(p.lower() in dictionary for p in parts)

    try:
        start = content.find('[')
        end = content.rfind(']') + 1
        if start == -1 or end == 0:
            return [(w, w, 'kept') for w in batch]
        data = json.loads(content[start:end])
        results = []
        for i, w in enumerate(batch):
            raw = data[i] if i < len(data) and isinstance(data[i], str) else w
            fixed = raw.strip()
            if fixed == w:
                results.append((w, w, 'kept'))
            elif fixed.replace(' ', '') == w.replace(' ', '') and all_parts_valid(fixed):
                results.append((w, fixed, 'fixed'))
            else:
                results.append((w, fixed, 'rejected'))
        return results
    except Exception:
        return [(w, w, 'kept') for w in batch]


def process_batch(batch, key_manager, dictionary):
    key = key_manager.next_key()
    for attempt in range(3):
        try:
            content = call_nim(batch, key)
            return parse_response(content, batch, dictionary)
        except Exception:
            time.sleep(2)
    return [(w, w, 'kept') for w in batch]


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    key_manager = KeyManager(load_keys())

    words = load_filtered_vocab()
    dictionary = load_dictionary()
    english = load_english()
    print(f"Loaded {len(words)} filtered vocab words, {len(dictionary)} dict, {len(english)} english")

    # Keep words that can't be Vietnamese (fragments, English, codes, repeated chars)
    to_split = [w for w in words if could_be_vietnamese(w, english)]
    split_set = set(to_split)
    not_viet = [w for w in words if w not in split_set]
    print(f"To split: {len(to_split)}, not Vietnamese (kept): {len(not_viet)}")

    batches = [to_split[i:i + BATCH_SIZE] for i in range(0, len(to_split), BATCH_SIZE)]
    print(f"Processing {len(batches)} batches of up to {BATCH_SIZE} words...")

    changed = 0
    kept = len(not_viet)
    rejected = 0
    # Open output files and write each batch result immediately
    with open(FIX_FILE, "w", encoding="utf-8") as f_fix, \
         open(KEPT_FILE, "w", encoding="utf-8") as f_kept, \
         open(ERROR_FILE, "w", encoding="utf-8") as f_err, \
         ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Write non-Vietnamese words to kept right away
        for w in not_viet:
            f_kept.write(f"{w}\n")
        f_kept.flush()
        futures = [executor.submit(process_batch, b, key_manager, dictionary) for b in batches]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Splitting"):
            for orig, fixed, status in fut.result():
                if status == 'fixed':
                    f_fix.write(f"{orig} - {fixed}\n")
                    changed += 1
                elif status == 'rejected':
                    f_err.write(f"{orig} - {fixed}\n")
                    rejected += 1
                else:
                    f_kept.write(f"{orig}\n")
                    kept += 1
            f_fix.flush()
            f_kept.flush()
            f_err.flush()

    print(f"\nDone. {changed} split, {kept} kept, {rejected} rejected")
    print(f"Fixes  -> {FIX_FILE}")
    print(f"Kept   -> {KEPT_FILE}")
    print(f"Errors -> {ERROR_FILE}")


if __name__ == "__main__":
    main()