import os
import glob
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.path.join(BASE_DIR, "work_dir")
DATA_DIR = os.path.join(BASE_DIR, "data")
VOCAB_FILE = os.path.join(WORK_DIR, "vocab.txt")
FILTERED_VOCAB_FILE = os.path.join(WORK_DIR, "vocab_filtered.txt")

DICT_FILES = [
    os.path.join(DATA_DIR, "tudien.txt"),
    os.path.join(DATA_DIR, "abbreviation.txt"),
    os.path.join(DATA_DIR, "doanhnghiep.txt"),
    os.path.join(DATA_DIR, "facility.txt"),
    os.path.join(DATA_DIR, "words.txt"),
    os.path.join(DATA_DIR, "acronyms.txt"),
    os.path.join(DATA_DIR, "meaningful_words.txt"),
    os.path.join(DATA_DIR, "names.txt"),
    os.path.join(DATA_DIR, "english_words.txt"),
    os.path.join(DATA_DIR, "scientificx.txt"),
]
LUATVIETNAM_TERMS = os.path.join(DATA_DIR, "luatvietnam_terms.txt")

# Legal document abbreviations (prefixes to filter)
LEGAL_ABBREVIATIONS = {
    "nq", "qd", "ct", "qc", "qyđ", "tc", "tb", "hd", "ctr", "kh", "pa", "đa", "da",
    "bc", "bb", "ttr", "hđ", "cđ", "bgn", "btt", "guq", "gm", "ggt", "gnp", "pg",
    "pc", "pb", "sy", "trs", "sl", "tm", "q", "kt", "tl", "tuq", "nđ-cp", "qh",
    "blds", "blhs", "bltths", "blttds", "vbqppl", "ubnd", "hđnd"
}


def load_dictionary():
    """Load all dictionary files into a set of lowercase words."""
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

    # Load luatvietnam terms and extract first-char abbreviations
    if os.path.isfile(LUATVIETNAM_TERMS):
        with open(LUATVIETNAM_TERMS, encoding="utf-8", errors="ignore") as f:
            for line in f:
                term = line.strip()
                if not term:
                    continue
                # Skip if contains any digit
                if re.search(r'\d', term):
                    continue
                words = term.split()
                # Only terms with more than 3 words
                if len(words) > 3:
                    # First character of each word
                    abbr = ''.join(w[0].lower() for w in words if w)
                    if abbr:
                        dictionary.add(abbr)
    return dictionary


def is_filtered(word, dictionary, prefixes):
    """Check if word is in dictionary or starts with any prefix."""
    w = word.lower()
    if w in dictionary:
        return True
    for prefix in prefixes:
        if w.startswith(prefix):
            return True
    return False

def main():
    if not os.path.isfile(VOCAB_FILE):
        print(f"Vocab file not found: {VOCAB_FILE}. Run build_vocab.py first.")
        return
    
    dictionary = load_dictionary()
    print(f"Dictionary words: {len(dictionary):,}")
    print(f"Legal abbreviation prefixes: {len(LEGAL_ABBREVIATIONS)}")
    
    kept = 0
    removed = 0
    
    with open(VOCAB_FILE, encoding="utf-8") as fin, \
         open(FILTERED_VOCAB_FILE, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            word = parts[0]
            count = parts[1] if len(parts) > 1 else ""
            if is_filtered(word, dictionary, LEGAL_ABBREVIATIONS):
                removed += 1
                continue
            fout.write(f"{word}\t{count}\n")
            kept += 1
    
    print(f"Kept: {kept:,}")
    print(f"Removed (in dictionary or abbreviation prefix): {removed:,}")
    print(f"Saved -> {FILTERED_VOCAB_FILE}")

if __name__ == "__main__":
    main()