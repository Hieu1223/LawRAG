#!/usr/bin/env python
"""
extract_fields_nim.py
─────────────────────
Stage 2: use NVIDIA NIM (Nemotron 3 Super 120B, fallback Nano) to extract
structured fields from a split-case JSON (DAU_VU_AN, NOI_DUNG_VU_AN, QUYET_DINH).

Output JSON format (per spec):
{
  "filename": "...",
  "case_type": "so_tham | phuc_tham | unknown",
  "Danh_sach_bi_cao": ["raw text block per defendant", ...],
  "Nguoi_tham_gia": "raw related-participants text or null",
  "Noi_dung_vu_an": {
    "Qua_trinh_dieu_tra": "...",
    "Ket_luan_cac_ben": "..."
  },
  "Nhan_dinh_cua_toa_an": {"[1]": "...", "[2]": "...", "[n]": "..."},
  "QUYET_DINH": "raw verdict text"
}

Output: work_dir/extracted_fields/{filename}.json

Usage:
    python src/process/extract_fields_nim.py
    python src/process/extract_fields_nim.py --file <name>.json
"""

import os
import re
import sys
import json
import time
import threading
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = BASE_DIR / "work_dir"
INPUT_DIR = WORK_DIR / "split_case"
OUTPUT_DIR = WORK_DIR / "extracted_fields"
KEYS_FILE = BASE_DIR / "env" / "nim.txt"

INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
PRIMARY_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
FALLBACK_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
MAX_WORKERS = 4
MAX_TOKENS = 8192

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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


def detect_case_type(dau: str, noi: str) -> str:
    t = (dau + " " + noi[:2000]).upper()
    if "PHUC THAM" in t:
        return "phuc_tham"
    if "SO THAM" in t:
        return "so_tham"
    return "unknown"


def build_prompt(dau: str, noi: str, qd: str) -> str:
    return f"""Bạn là chuyên gia trích xuất thông tin từ bản án hình sự Việt Nam. Từ 3 phần văn bản gốc dưới đây, trích xuất JSON. GIỮ NGUYÊN văn bản gốc (raw text), KHÔNG sửa, KHÔNG tóm tắt.

=== PHẦN ĐẦU VỤ ÁN (court + parties) ===
{dau}

=== NỘI DUNG VỤ ÁN ===
{noi}

=== QUYẾT ĐỊNH ===
{qd}

Trả về JSON object với các khóa:
- "Danh_sach_bi_cao": mảng, MỖI phần tử là raw text của MỘT bị cáo (giữ nguyên thông tin cá nhân/ lý lịch; nếu không tách được chỉ tên thì giữ cả khối mở đầu).
- "Nguoi_tham_gia": raw text phần người có quyền lợi/người liên quan/người bị hại/người làm chứng... (từ PHẦN ĐẦU VỤ ÁN). Null nếu không có.
- "Qua_trinh_dieu_tra": raw text quá trình điều tra/tình tiết trước dấu bản cáo trạng/ý kiến VKS (đầu phần NỘI DUNG, bỏ tiêu đề NỘI DUNG VỤ ÁN).
- "Ket_luan_cac_ben": raw text từ dấu bản cáo trạng/ý kiến VKS trở đi (kết luận truy tố, ý kiến các bên).
- "Nhan_dinh_cua_toa_an": object, các khóa "[1]", "[2]", ... theo số thứ tự nhận định; giá trị là raw text từng điểm (bỏ dấu [n]). Nếu không có số thì để cả phần nhận định dưới "[1]".
- "QUYET_DINH": raw text phần quyết định (copy nguyên).

Chỉ trả về JSON. Không thêm giải thích."""


def call_nim(dau: str, noi: str, qd: str, key: str) -> str:
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    payload = {
        "model": PRIMARY_MODEL,
        "messages": [{"role": "user", "content": build_prompt(dau, noi, qd)}],
        "temperature": 0.0,
        "max_tokens": MAX_TOKENS,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = requests.post(INVOKE_URL, headers=headers, json=payload, timeout=300)
    if resp.status_code in (404, 410) and payload["model"] == PRIMARY_MODEL:
        # Primary model unavailable -> retry with fallback
        payload["model"] = FALLBACK_MODEL
        resp = requests.post(INVOKE_URL, headers=headers, json=payload, timeout=300)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def parse_response(content: str) -> dict:
    try:
        start = content.find('{')
        end = content.rfind('}') + 1
        if start == -1 or end == 0:
            return {}
        return json.loads(content[start:end])
    except Exception:
        return {}


def _as_list(v) -> list:
    if isinstance(v, list):
        return [str(x) for x in v]
    if isinstance(v, str) and v.strip():
        return [v]
    return []


def _as_index_dict(v) -> dict:
    if isinstance(v, dict):
        return {str(k): str(val) for k, val in v.items()}
    if isinstance(v, str) and v.strip():
        return {"[1]": v}
    return {}


def process_file(filepath: Path, key_manager: KeyManager) -> dict:
    data = json.loads(filepath.read_text(encoding="utf-8"))
    dau = data.get("DAU_VU_AN") or ""
    noi = data.get("NOI_DUNG_VU_AN") or ""
    qd = data.get("QUYET_DINH") or ""
    case_type = detect_case_type(dau, noi)

    key = key_manager.next_key()
    ex = {}
    for attempt in range(3):
        try:
            ex = parse_response(call_nim(dau, noi, qd, key))
            if ex:
                break
        except Exception:
            time.sleep(2)

    return {
        "filename": data.get("filename", filepath.name),
        "case_type": case_type,
        "Danh_sach_bi_cao": _as_list(ex.get("Danh_sach_bi_cao")),
        "Nguoi_tham_gia": ex.get("Nguoi_tham_gia") or None,
        "Noi_dung_vu_an": {
            "Qua_trinh_dieu_tra": ex.get("Qua_trinh_dieu_tra", ""),
            "Ket_luan_cac_ben": ex.get("Ket_luan_cac_ben", ""),
        },
        "Nhan_dinh_cua_toa_an": _as_index_dict(ex.get("Nhan_dinh_cua_toa_an")),
        "QUYET_DINH": ex.get("QUYET_DINH", qd),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="NIM stage2 field extraction from split-case JSON")
    ap.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--file", help="Process a single file")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    key_manager = KeyManager(load_keys())

    files = [args.input_dir / args.file] if args.file else sorted(args.input_dir.glob("*.json"))
    pending = [f for f in files if not (args.output_dir / f.name).exists()]
    print(f"Processing {len(pending)}/{len(files)} file(s) (skipping {len(files)-len(pending)} done)")

    ok = 0
    fail = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(process_file, fp, key_manager): fp for fp in pending}
        for fut in tqdm(as_completed(futs), total=len(pending), desc="Extracting"):
            fp = futs[fut]
            try:
                result = fut.result()
                with open(args.output_dir / fp.name, "w", encoding="utf-8") as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                ok += 1
            except Exception as e:
                print(f"  Error {fp.name}: {e}")
                fail += 1

    print(f"\nDone. OK: {ok}, Failed: {fail}")
    return 0


if __name__ == "__main__":
    sys.exit(main())