#!/usr/bin/env python
"""
fill_template_nim.py
────────────────────
Fill the stage3 structured template from stage2 extracted fields using NVIDIA NIM
(Nemotron 3 Nano). NIM-based port of ref/code/fill_template_aistudio.py.

Input  (stage2): work_dir/extracted_fields/{name}.json
Output (stage3): work_dir/structured_json/{name}.json

Usage:
    python src/process/fill_template_nim.py
    python src/process/fill_template_nim.py --file <name>.json
    python src/process/fill_template_nim.py --first-n 5
"""

import os
import re
import sys
import json
import time
import glob
import argparse
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from process.schemas import LLMExtractionOutput, build_json_schema_prompt

BASE_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = BASE_DIR / "work_dir"
INPUT_DIR = WORK_DIR / "extracted_fields"
OUTPUT_DIR = WORK_DIR / "structured_json"
KEYS_FILE = BASE_DIR / "env" / "nim.txt"

INVOKE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
PRIMARY_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
FALLBACK_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
MAX_WORKERS = 4
MAX_TOKENS = 8192
REQUEST_TIMEOUT = 300
RETRY_ATTEMPTS = 3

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


def extract_json_from_response(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        inner = lines[1:]
        if inner and inner[-1].strip() == "```":
            inner = inner[:-1]
        text = "\n".join(inner).strip()
    return text


def build_system_prompt() -> str:
    return f"""You are an expert legal data extraction AI. Extract the provided Vietnamese caselaw text into the exact JSON schema requested.

CRITICAL INSTRUCTION FOR LEGAL CITATIONS (Can_Cu_Dieu_Luat):
Handle hierarchical legal citations like a "valid parenthesis" distribution problem. Higher-level units (Điều) apply to preceding lower-level units (Khoản, Điểm) in the current phrase.
1. "điểm s khoản 1, 2 Điều 51" -> (Dieu 51, Khoan 1, Diem s) AND (Dieu 51, Khoan 2, Diem null). Do NOT apply 'điểm s' to 'khoản 2'.
2. "điểm c, d khoản 2, khoản 5 Điều 355" -> (Dieu 355, Khoan 2, Diem c) AND (Dieu 355, Khoan 2, Diem d) AND (Dieu 355, Khoan 5, Diem null).

CRITICAL INSTRUCTION FOR NHẬN ĐỊNH CỦA TÒA ÁN (Indexes):
In "NHẬN ĐINH CUA TOA AN" there are numerical keys (e.g. "[1]", "[2]") describing particular matters (aggravating/mitigating factors, additional fine).
For fields requiring an index (Hinh_Phat_Bo_Sung_index, Tang_nang_index, Giam_nhe_index):
1. Select the numerical index corresponding to the text describing the matter.
2. Extract the integer from the key (e.g., 1 for "[1]").
3. Fill the required text field (e.g., Tang_nang).
4. Save the integer index to the corresponding index field.
5. If the matter is absent, leave text field "" and index null.

Respond with ONLY a valid JSON object. Do NOT include any explanation or markdown fences.

JSON SCHEMA:
{build_json_schema_prompt(LLMExtractionOutput)}
"""


def build_user_content(stage2: dict) -> str:
    return f"""
--- DANH SACH BI CAO VA NGUOI LIEN QUAN ---
{json.dumps(stage2.get('Danh_sach_bi_cao', []), ensure_ascii=False)}

--- KET LUAN CUA CAC BEN (VIEN KIEM SAT) ---
{stage2.get('Noi_dung_vu_an', {}).get('Ket_luan_cac_ben', '')}

--- NHAN DINH CUA TOA AN ---
{json.dumps(stage2.get('Nhan_dinh_cua_toa_an', {}), ensure_ascii=False, indent=2)}

--- QUYET DINH CUA TOA AN ---
{stage2.get('QUYET_DINH', '')}
"""


def call_nim(system_prompt: str, user_content: str, key: str) -> tuple[str, dict]:
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    full = f"{system_prompt.strip()}\n\n{user_content.strip()}"
    payload = {
        "model": PRIMARY_MODEL,
        "messages": [{"role": "user", "content": full}],
        "temperature": 0.0,
        "max_tokens": MAX_TOKENS,
        "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = requests.post(INVOKE_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
    if resp.status_code in (404, 410) and payload["model"] == PRIMARY_MODEL:
        payload["model"] = FALLBACK_MODEL
        resp = requests.post(INVOKE_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    used_model = data.get("model", payload["model"])
    usage_obj = data.get("usage", {})
    usage = {
        "prompt_tokens": usage_obj.get("prompt_tokens", 0),
        "completion_tokens": usage_obj.get("completion_tokens", 0),
        "total_tokens": usage_obj.get("total_tokens", 0),
        "provider": "nim",
        "model": used_model,
    }
    return content, usage


def process_file(filepath: Path, key_manager: KeyManager, skip_existing: bool) -> tuple[float, str]:
    out_path = OUTPUT_DIR / filepath.name
    if skip_existing and out_path.exists():
        return 0.0, "skipped"

    stage2 = json.loads(filepath.read_text(encoding="utf-8"))
    filename = filepath.name

    stage3 = {
        "THONG_TIN_CHUNG": {
            "Ma_Ban_An": filename.replace(".json", ""),
            "Thong_Tin_Bi_Cao": [],
            "Thong_Tin_Nguoi_Tham_Gia_To_Tung": stage2.get("Nguoi_tham_gia", ""),
        },
        "NOI_DUNG_VU_AN": stage2.get("Noi_dung_vu_an", {}).get("Qua_trinh_dieu_tra", ""),
        "NHAN_DINH_CUA_TOA_AN": stage2.get("Nhan_dinh_cua_toa_an", {}),
        "De_Nghi_Cua_Vien_Kiem_Sat": [],
        "PHAN_QUYET_CUA_TOA_SO_THAM": [],
    }

    system_prompt = build_system_prompt()
    user_content = build_user_content(stage2)

    status = "success"
    usage_calls = []
    key = key_manager.next_key()
    try:
        parsed = None
        last_err = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                raw, usage = call_nim(system_prompt, user_content, key)
                cleaned = extract_json_from_response(raw)
                parsed = LLMExtractionOutput.model_validate(json.loads(cleaned))
                usage_calls.append({"name": "llm_extraction", **usage})
                break
            except Exception as e:
                last_err = e
                time.sleep(2)
        if parsed is None:
            raise last_err

        stage3["THONG_TIN_CHUNG"]["Thong_Tin_Bi_Cao"] = [
            d.model_dump(exclude_none=True) for d in parsed.THONG_TIN_BI_CAO
        ]
        stage3["De_Nghi_Cua_Vien_Kiem_Sat"] = [
            d.model_dump(exclude_none=True) for d in parsed.DE_NGHI_CUA_VIEN_KIEM_SAT
        ]
        stage3["PHAN_QUYET_CUA_TOA_SO_THAM"] = [
            v.model_dump(exclude_none=True) for v in parsed.PHAN_QUYET_CUA_TOA_SO_THAM
        ]

        for item in stage3["De_Nghi_Cua_Vien_Kiem_Sat"]:
            if isinstance(item, dict) and isinstance(item.get("Pham_Toi"), str):
                t = item["Pham_Toi"].strip()
                item["Pham_Toi"] = [t] if t else []

        missing = False
        for v in parsed.PHAN_QUYET_CUA_TOA_SO_THAM:
            if not v.Tang_nang or v.Tang_nang_index is None:
                missing = True
            if not v.Giam_nhe or v.Giam_nhe_index is None:
                missing = True
            if not v.Hinh_Phat_Bo_Sung or v.Hinh_Phat_Bo_Sung_index is None:
                missing = True
        if missing:
            status = "success_missing_fields"

        stage3["_usage"] = {"api": "NIM (nemotron-3-nano)", "calls": usage_calls}
    except Exception as e:
        stage3.setdefault("_warnings", []).append(f"Extraction failed: {e}")
        status = "failed"

    if status != "failed":
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(stage3, f, ensure_ascii=False, indent=2)

    return 0.0, status


def main() -> int:
    ap = argparse.ArgumentParser(description="Fill stage3 template from stage2 via NIM")
    ap.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    ap.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    ap.add_argument("--file", help="Process a single file")
    ap.add_argument("--first-n", type=int, default=None, help="Process first N files")
    ap.add_argument("--reprocess", action="store_true", help="Overwrite existing outputs")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    key_manager = KeyManager(load_keys())
    skip_existing = not args.reprocess

    if args.file:
        files = [args.input_dir / args.file]
    else:
        files = sorted(glob.glob(os.path.join(args.input_dir, "*.json")))
        if args.first_n is not None:
            files = files[: args.first_n]

    print(f"Processing {len(files)} file(s) (skip_existing={skip_existing})")

    ok = skipped = failed = missing = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(process_file, Path(f), key_manager, skip_existing): f for f in files}
        for fut in tqdm(as_completed(futs), total=len(files), desc="Filling"):
            f = futs[fut]
            try:
                _, status = fut.result()
                if status == "skipped":
                    skipped += 1
                elif status == "failed":
                    failed += 1
                    with open(args.output_dir / "failed_files.txt", "a", encoding="utf-8") as fh:
                        fh.write(f"{os.path.basename(f)}\n")
                elif status == "success_missing_fields":
                    missing += 1
                    with open(args.output_dir / "missing_fields_files.txt", "a", encoding="utf-8") as fh:
                        fh.write(f"{os.path.basename(f)}\n")
                else:
                    ok += 1
            except Exception as e:
                failed += 1
                print(f"  Error {os.path.basename(f)}: {e}")

    print(f"\nDone. OK: {ok}, Missing: {missing}, Skipped: {skipped}, Failed: {failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())