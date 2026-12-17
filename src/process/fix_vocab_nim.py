import os
import json
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
FILTERED_VOCAB_FILE = os.path.join(WORK_DIR, "vocab_filtered.txt")
FIX_DIR = os.path.join(WORK_DIR, "fix_vocab")
NIM_FIX_FILE = os.path.join(FIX_DIR, "vocab_nim_fixes.txt")

KEYS_FILE = os.path.join(BASE_DIR, "env", "nim.txt")

INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
MAX_WORKERS = 5
BATCH_SIZE = 10
MAX_TOKENS = 2048

os.makedirs(FIX_DIR, exist_ok=True)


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
    with open(KEYS_FILE, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_dictionary():
    """Load full dictionary for validation."""
    DATA_DIR = os.path.join(BASE_DIR, "data")
    dict_files = [
        "tudien.txt", "abbreviation.txt", "doanhnghiep.txt",
        "facility.txt", "words.txt", "acronyms.txt",
        "meaningful_words.txt", "names.txt", "english_words.txt",
        "scientificx.txt"
    ]
    dictionary = set()
    for dict_file in dict_files:
        path = os.path.join(DATA_DIR, dict_file)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                word = line.strip().lower()
                if word:
                    for w in word.split():
                        if w:
                            dictionary.add(w)
    return dictionary


def build_prompt(batch):
    """Build prompt for NIM API."""
    terms = "\n".join(f"{i+1}. {term}" for i, term in enumerate(batch))
    return f"""Bạn là chuyên gia sửa lỗi OCR cho tiếng Việt. Dưới đây là {len(batch)} từ vựng có thể bị lỗi OCR (không có ngữ cảnh câu). Hãy sửa từng từ thành từ tiếng Việt đúng chính tả nhất.

Danh sách từ cần sửa:
{terms}

Yêu cầu:
- Chỉ trả về JSON array chứa các string theo format "từ_gốc: từ_đã_sửa"
- Nếu không có ngữ cảnh và không thể xác định sửa, để "từ_đã_sửa" = "từ_gốc"
- Giữ nguyên thứ tự
- Không thêm giải thích

Ví dụ format:
["quy3t: quyết", "nhan: nhân", "xyz: xyz"]"""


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
    resp = requests.post(INVOKE_URL, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    result = resp.json()
    content = result["choices"][0]["message"]["content"]
    return content


def parse_response(content, batch):
    """Parse NIM response and return list of (original, fixed) tuples."""
    try:
        start = content.find('[')
        end = content.rfind(']') + 1
        if start == -1 or end == 0:
            return [(term, term) for term in batch]
        json_str = content[start:end]
        data = json.loads(json_str)
        results = []
        for item in data:
            if isinstance(item, str) and ':' in item:
                orig, fixed = item.split(':', 1)
                orig = orig.strip()
                fixed = fixed.strip()
                if orig in batch:
                    results.append((orig, fixed if fixed else orig))
        # Fill missing with same (no context -> keep same)
        for term in batch:
            if not any(r[0] == term for r in results):
                results.append((term, term))
        return results[:len(batch)]
    except Exception:
        return [(term, term) for term in batch]


def process_batch(batch, key_manager):
    key = key_manager.next_key()
    for attempt in range(3):
        try:
            content = call_nim(batch, key)
            return parse_response(content, batch)
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {e}")
            time.sleep(2)
    return [(term, term) for term in batch]


def main():
    # Load dictionary
    dictionary = load_dictionary()
    print(f"Loaded dictionary: {len(dictionary)} words")
    
    # Load filtered vocab
    if not os.path.isfile(FILTERED_VOCAB_FILE):
        print(f"Filtered vocab not found: {FILTERED_VOCAB_FILE}")
        return
    
    # Load already fixed from rule-based
    already_fixed = set()
    rule_fix_file = os.path.join(FIX_DIR, "vocab_fixes.txt")
    if os.path.isfile(rule_fix_file):
        with open(rule_fix_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split("\t")
                    if parts:
                        already_fixed.add(parts[0])
    
    # Get terms that need fixing (not in dictionary, not already fixed)
    terms_to_fix = []
    with open(FILTERED_VOCAB_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            word = line.split("\t")[0]
            if word.lower() not in dictionary and word not in already_fixed:
                terms_to_fix.append(word)
    
    print(f"Terms needing NIM fix: {len(terms_to_fix)}")
    
    # Test with first 10 terms
    test_terms = terms_to_fix[:10]
    print(f"\nTesting with first {len(test_terms)} terms:")
    for t in test_terms:
        try:
            print(f"  {t}")
        except:
            print(f"  {t.encode('ascii', 'replace').decode()}")
    
    key_manager = KeyManager(load_keys())
    test_results = process_batch(test_terms, key_manager)
    
    print("\nTest results:")
    for orig, fixed in test_results:
        status = "FIXED" if orig != fixed else "SAME"
        try:
            print(f"  {orig} -> {fixed} [{status}]")
        except:
            print(f"  {orig.encode('ascii', 'replace').decode()} -> {fixed.encode('ascii', 'replace').decode()} [{status}]")
    
    # Auto-continue for testing
    print("\nAuto-continuing with all terms...")
    
    # Process all terms in batches
    all_fixes = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = []
        for i in range(0, len(terms_to_fix), BATCH_SIZE):
            batch = terms_to_fix[i:i+BATCH_SIZE]
            futures.append(executor.submit(process_batch, batch, key_manager))
        
        for fut in as_completed(futures):
            results = fut.result()
            all_fixes.extend(results)
    
    # Write results (all pairs; same = no fix / no context)
    with open(NIM_FIX_FILE, "w", encoding="utf-8") as f:
        for orig, fixed in all_fixes:
            f.write(f"{orig}\t{fixed}\n")
    
    fixed_count = sum(1 for orig, fixed in all_fixes if orig != fixed)
    try:
        print(f"\nDone. Fixed {fixed_count} out of {len(all_fixes)} terms")
        print(f"Saved -> {NIM_FIX_FILE}")
    except:
        print(f"\nDone. Fixed {fixed_count} out of {len(all_fixes)} terms")


if __name__ == "__main__":
    main()