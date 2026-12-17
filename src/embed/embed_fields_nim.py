#!/usr/bin/env python
"""
embed_fields_nim.py
───────────────────
Field-level vector embeddings (NVIDIA NIM nemotron-3.5-embed-8b) for each
structured case JSON in work_dir/structured_json.

Embedded fields:
  - noi_dung                 : NOI_DUNG_VU_AN
  - nhan_dinh                : each item of NHAN_DINH_CUA_TOA_AN
  - hoan_canh                : Hoan_Canh_Gia_Dinh per defendant
  - thong_tin_nguoi_tham_gia : THONG_TIN_CHUNG.Thong_Tin_Nguoi_Tham_Gia_To_Tung
  - de_nghi_vien_kiem_sat    : each De_Nghi_Cua_Vien_Kiem_Sat entry
  - pham_toi                 : unique crime strings (De_Nghi + PHAN_QUYET)

Output: work_dir/embed/{same filename}.json
{
  "filename": ..., "ma_ban_an": ..., "model": ...,
  "fields": {
    "<field>": [{"key": ..., "text": ..., "vector": [floats]}], ...
  }
}

Usage:
    python src/embed/embed_fields_nim.py
    python src/embed/embed_fields_nim.py --file <name>.json --overwrite
"""

import sys
import json
import time
import hashlib
import threading
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = BASE_DIR / "work_dir"
INPUT_DIR = WORK_DIR / "structured_json"
OUTPUT_DIR = WORK_DIR / "embed"
KEYS_FILE = BASE_DIR / "env" / "nim.txt"

INVOKE_URL = "https://integrate.api.nvidia.com/v1/embeddings"
MODEL = "nvidia/nemotron-3.5-embed-8b"
INPUT_TYPE = "passage"
MAX_WORKERS = 4
BATCH_SIZE = 8
MAX_CHUNK_CHARS = 3000


class KeyManager:
    def __init__(self, keys):
        if not keys:
            raise ValueError("No API keys provided")
        self._keys = list(keys)
        self._lock = threading.Lock()
        self._index = 0

    def __call__(self):
        with self._lock:
            key = self._keys[self._index % len(self._keys)]
            self._index += 1
            return key


def load_keys():
    if not KEYS_FILE.exists():
        raise FileNotFoundError(f"Keys file not found: {KEYS_FILE}")
    with open(KEYS_FILE, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list:
    """Split long field text on paragraph boundaries into embeddable chunks."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    chunks = []
    buf = ""
    for para in text.split("\n\n"):
        for piece in _hard_split(para, max_chars):
            if buf and len(buf) + len(piece) + 2 > max_chars:
                chunks.append(buf.strip())
                buf = piece
            else:
                buf = (buf + "\n\n" + piece) if buf else piece
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def _hard_split(para: str, max_chars: int) -> list:
    if len(para) <= max_chars:
        return [para]
    return [para[i:i + max_chars] for i in range(0, len(para), max_chars)]


def embed_texts(texts: list, key_manager: KeyManager) -> list:
    """Embed a list of texts, batched; returns list of vectors (None on failure)."""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]
        headers = {
            "Authorization": f"Bearer {key_manager()}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        payload = {
            "model": MODEL,
            "input": batch,
            "input_type": INPUT_TYPE,
            "encoding_format": "float",
            "truncate": "END",
        }
        data = None
        for attempt in range(4):
            try:
                resp = requests.post(INVOKE_URL, headers=headers, json=payload, timeout=120)
                if resp.status_code == 429:
                    time.sleep(3 * (attempt + 1))
                    headers["Authorization"] = f"Bearer {key_manager()}"
                    continue
                resp.raise_for_status()
                data = resp.json()["data"]
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
                headers["Authorization"] = f"Bearer {key_manager()}"
        if data is None or len(data) != len(batch):
            vectors.extend([None] * len(batch))
        else:
            vectors.extend([item["embedding"] for item in sorted(data, key=lambda d: d.get("index", 0))])
    return vectors


def collect_fields(data: dict) -> dict:
    """Map source JSON -> {field_name: [(key, text), ...]} before chunking."""
    fields = {}

    noi_dung = data.get("NOI_DUNG_VU_AN") or ""
    fields["noi_dung"] = [("full", noi_dung)]

    nd = data.get("NHAN_DINH_CUA_TOA_AN") or {}
    if isinstance(nd, dict):
        fields["nhan_dinh"] = [(str(k), v) for k, v in nd.items() if v]
    elif nd:
        fields["nhan_dinh"] = [("[1]", str(nd))]

    ttc = data.get("THONG_TIN_CHUNG") or {}
    hc = []
    for i, bc in enumerate(ttc.get("Thong_Tin_Bi_Cao") or [], start=1):
        if isinstance(bc, dict) and bc.get("Hoan_Canh_Gia_Dinh"):
            hc.append((f"bi_cao_{i}:{bc.get('Ho_Ten', '')}", bc["Hoan_Canh_Gia_Dinh"]))
    fields["hoan_canh"] = hc

    ttng = ttc.get("Thong_Tin_Nguoi_Tham_Gia_To_Tung") or ""
    fields["thong_tin_nguoi_tham_gia"] = [("full", ttng)] if ttng else []

    dn_list = data.get("De_Nghi_Cua_Vien_Kiem_Sat") or []
    dn = []
    crimes = []
    for i, item in enumerate(dn_list, start=1):
        if not isinstance(item, dict):
            continue
        text = f"Bị cáo: {item.get('Bi_Cao', '')}. Đề nghị: {', '.join(item.get('Pham_Toi') or [])}"
        extra = {k: v for k, v in item.items() if k not in ("Bi_Cao", "Pham_Toi")}
        if extra:
            text += " " + json.dumps(extra, ensure_ascii=False)
        dn.append((f"[{i}]", text))
        crimes.extend(item.get("Pham_Toi") or [])

    pq_list = data.get("PHAN_QUYET_CUA_TOA_SO_THAM") or []
    for item in pq_list:
        if isinstance(item, dict):
            crimes.extend(item.get("Pham_Toi") or [])

    fields["de_nghi_vien_kiem_sat"] = dn
    seen = set()
    pt = []
    for c in crimes:
        c = (c or "").strip()
        if c and c.lower() not in seen:
            seen.add(c.lower())
            pt.append((hashlib.md5(c.encode()).hexdigest()[:8], c))
    fields["pham_toi"] = pt

    return fields


def process_file(filepath: Path, key_manager: KeyManager) -> dict:
    data = json.loads(filepath.read_text(encoding="utf-8"))
    ttc = data.get("THONG_TIN_CHUNG") or {}
    fields_raw = collect_fields(data)

    out_fields = {}
    for name, items in fields_raw.items():
        chunks = []  # (key, text) after chunking
        for key, text in items:
            parts = chunk_text(text)
            for j, part in enumerate(parts, start=1):
                ckey = key if len(parts) == 1 else f"{key}#c{j}"
                chunks.append((ckey, part))
        out_fields[name] = chunks

    flat = [(name, key, text) for name, chunks in out_fields.items() for key, text in chunks]
    vectors = embed_texts([t for _, _, t in flat], key_manager) if flat else []

    result = {
        "filename": filepath.name,
        "ma_ban_an": ttc.get("Ma_Ban_An"),
        "model": MODEL,
        "dims": len(vectors[0]) if vectors and vectors[0] else None,
        "fields": {},
    }
    vi = 0
    for name, chunks in out_fields.items():
        entries = []
        for key, text in chunks:
            vec = vectors[vi] if vi < len(vectors) else None
            entries.append({"key": key, "text": text, "vector": vec})
            vi += 1
        result["fields"][name] = entries

    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="NIM field-level embeddings for structured case JSONs")
    ap.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--file", help="Process a single file")
    ap.add_argument("--overwrite", action="store_true", help="Re-embed files that already have output")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    key_manager = KeyManager(load_keys())

    files = [args.input_dir / args.file] if args.file else sorted(args.input_dir.glob("*.json"))
    if args.overwrite:
        pending = files
    else:
        pending = [f for f in files if not (args.output_dir / f.name).exists()]
    print(f"Processing {len(pending)}/{len(files)} file(s) (skipping {len(files)-len(pending)} done)")

    ok = 0
    fail = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(process_file, fp, key_manager): fp for fp in pending}
        for fut in tqdm(as_completed(futs), total=len(pending), desc="Embedding"):
            fp = futs[fut]
            try:
                result = fut.result()
                with open(args.output_dir / fp.name, "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False)
                if any(v is None for entries in result["fields"].values() for v in (e["vector"] for e in entries)):
                    print(f"  Partial failure (null vectors): {fp.name}")
                    fail += 1
                else:
                    ok += 1
            except Exception as e:
                print(f"  Error {fp.name}: {e}")
                fail += 1

    print(f"\nDone. OK: {ok}, Failed/partial: {fail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
