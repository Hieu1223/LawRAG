import os
import glob
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
DATA_DIR = os.path.join(BASE_DIR, "data")
FILTERED_VOCAB_FILE = os.path.join(WORK_DIR, "vocab_filtered.txt")
FIX_DIR = os.path.join(WORK_DIR, "fix_vocab")
FIX_FILE = os.path.join(FIX_DIR, "vocab_fixes.txt")

os.makedirs(FIX_DIR, exist_ok=True)

DICT_FILES = [
    os.path.join(DATA_DIR, "tudien.txt"),
    os.path.join(DATA_DIR, "abbreviation.txt"),
    os.path.join(DATA_DIR, "doanhnghiep.txt"),
    os.path.join(DATA_DIR, "facility.txt"),
    os.path.join(DATA_DIR, "words.txt"),
]

# 1. Common character substitutions
ocr_confusions = {
    "0": ["O", "o", "Q"],
    "O": ["0", "D", "Q"],
    "1": ["I", "l", "|", "7"],
    "I": ["1", "l", "|"],
    "l": ["1", "I", "|"],
    "2": ["Z"],
    "Z": ["2"],
    "5": ["S"],
    "S": ["5"],
    "6": ["G", "b"],
    "G": ["6", "C"],
    "8": ["B"],
    "B": ["8", "R"],
    "9": ["g", "q"],
    "a": ["o", "e"],
    "e": ["c", "o"],
    "c": ["e", "o"],
    "m": ["rn", "n"],
    "rn": ["m"],
    "n": ["r", "h"],
    "h": ["b", "n"],
    "u": ["v"],
    "v": ["u", "y"],
    "i": ["l", "j"],
    "j": ["i"],
    "f": ["t"],
    "t": ["f", "l"],
    "d": ["cl"],
    "cl": ["d"],
    "w": ["vv"],
    "vv": ["w"],
    "p": ["q"],
    "q": ["p", "g"],
}

# Corrupted character map from non-Vietnamese analysis
corrupted_charmap = {
    # En dash -> hyphen
    "–": "-",
    # Curly quotes -> straight quotes
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    # Combining diacritics -> remove (they should be part of the base character)
    "\u0300": "",  # combining grave
    "\u0301": "",  # combining acute
    "\u0309": "",  # combining hook above
    "\u0323": "",  # combining dot below
    "\u0303": "",  # combining tilde
    # Other common corruptions
    "•": "",
    "·": "",
    "…": "...",
    "×": "x",
    "÷": "/",
    "§": "S",
    "¶": "P",
    "†": "",
    "‡": "",
    "•": "",
    "○": "o",
    "●": "",
    "■": "",
    "□": "",
    "▲": "",
    "▼": "",
    "◆": "",
    "◇": "",
    "★": "",
    "☆": "",
    "☐": "",
    "☑": "",
    "☒": "",
    "✓": "",
    "✔": "",
    "✗": "",
    "✘": "",
    "←": "<-",
    "→": "->",
    "↑": "^",
    "↓": "v",
    "↔": "<->",
    "↵": "",
    "⇧": "",
    "⇪": "",
    "⌘": "",
    "⌥": "",
    "⌫": "",
    "⌦": "",
    "⏎": "",
    "␣": " ",
    "␤": "\n",
    "␍": "\r",
    "␊": "\n",
    "␌": "",
    "␍": "",
    "␏": "",
    "␐": "",
    "␑": "",
    "␒": "",
    "␓": "",
    "␔": "",
    "␕": "",
    "␖": "",
    "␗": "",
    "␘": "",
    "␙": "",
    "␚": "",
    "␛": "",
    "␜": "",
    "␝": "",
    "␞": "",
    "␟": "",
    "␠": " ",
    "␡": "",
}

# 2. Vietnamese-specific confusions
vietnamese_confusions = {
    "ă": ["â", "a"],
    "â": ["ă", "a"],
    "đ": ["d", "cl"],
    "ê": ["e"],
    "ô": ["o"],
    "ơ": ["o"],
    "ư": ["u"],
    "á": ["à", "ả", "ã", "ạ", "a"],
    "à": ["á", "ả", "ã", "ạ", "a"],
    "ả": ["á", "à", "ã", "ạ", "a"],
    "ã": ["á", "à", "ả", "ạ", "a"],
    "ạ": ["á", "à", "ả", "ã", "a"],
    "í": ["ì", "ỉ", "ĩ", "ị", "i"],
    "ó": ["ò", "ỏ", "õ", "ọ", "o"],
    "ú": ["ù", "ủ", "ũ", "ụ", "u"],
    "ý": ["ỳ", "ỷ", "ỹ", "ỵ", "y"],
    "ƣ" : ["ư"],
}

# 3. Common multi-character recognition errors
sequence_confusions = {
    "rn": "m",
    "cl": "d",
    "vv": "w",
    "li": "h",
    "Il": "H",
    "nn": "m",
    "ri": "n",
}

ALL_CONFUSIONS = {}
ALL_CONFUSIONS.update(ocr_confusions)
ALL_CONFUSIONS.update(vietnamese_confusions)
ALL_CONFUSIONS.update(corrupted_charmap)

# Build reverse mapping for quick lookup
CONFUSION_REVERSE = {}
for k, vs in ALL_CONFUSIONS.items():
    for v in vs:
        CONFUSION_REVERSE.setdefault(v, set()).add(k)


def load_dictionary():
    """Load full dictionary files for validation."""
    dictionary = set()
    for dict_file in DICT_FILES:
        if not os.path.isfile(dict_file):
            print(f"Warning: {dict_file} not found")
            continue
        with open(dict_file, encoding="utf-8", errors="ignore") as f:
            for line in f:
                word = line.strip().lower()
                if word:
                    for w in word.split():
                        if w:
                            dictionary.add(w)
    return dictionary


def generate_candidates(word):
    """Generate candidate corrections for a word using confusion mappings."""
    candidates = set()
    word_lower = word.lower()
    
    # Single character substitutions
    for i, ch in enumerate(word):
        if ch in ALL_CONFUSIONS:
            for replacement in ALL_CONFUSIONS[ch]:
                candidate = word[:i] + replacement + word[i+1:]
                candidates.add(candidate)
        # Check reverse mapping
        if ch in CONFUSION_REVERSE:
            for replacement in CONFUSION_REVERSE[ch]:
                candidate = word[:i] + replacement + word[i+1:]
                candidates.add(candidate)
    
    # Multi-character sequence substitutions
    for seq, replacement in sequence_confusions.items():
        if seq in word_lower:
            # Case-insensitive replacement preserving original case pattern
            start = 0
            while True:
                idx = word_lower.find(seq, start)
                if idx == -1:
                    break
                candidate = word[:idx] + replacement + word[idx+len(seq):]
                candidates.add(candidate)
                start = idx + 1
    
    return candidates


def main():
    dictionary = load_dictionary()
    print(f"Loaded dictionary: {len(dictionary)} words")
    
    if not os.path.isfile(FILTERED_VOCAB_FILE):
        print(f"Filtered vocab not found: {FILTERED_VOCAB_FILE}")
        return
    
    fixes = []
    
    with open(FILTERED_VOCAB_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            word = parts[0]
            count = parts[1] if len(parts) > 1 else ""
            
            # Skip if already in dictionary (should not happen with filtered vocab)
            if word.lower() in dictionary:
                continue
            
            candidates = generate_candidates(word)
            valid_candidates = [c for c in candidates if c.lower() in dictionary]
            
            if valid_candidates:
                fixes.append((word, count, valid_candidates))
    
    # Write fix file
    with open(FIX_FILE, "w", encoding="utf-8") as f:
        for word, count, candidates in fixes:
            f.write(f"{word}\t{count}\t{'; '.join(candidates)}\n")
    
    print(f"Found {len(fixes)} words with valid corrections")
    print(f"Saved -> {FIX_FILE}")


if __name__ == "__main__":
    main()