"""Script tải và giải nén bộ dữ liệu SGCC (State Grid Corporation of China).

Nguồn gốc (theo đề bài & bài báo [9]):
    https://github.com/henryRDlab/ElectricityTheftDetection
    Gồm 3 tệp nén chia phần: data.zip, data.z01, data.z02.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/henryRDlab/ElectricityTheftDetection/master/"
PARTS = ("data.z01", "data.z02", "data.zip")
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"
DEFAULT_METADATA_PATH = REPO_ROOT / "results" / "tables" / "data_metadata.json"


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Tính mã băm SHA-256 của tệp theo từng khối."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path) -> None:
    """Tải tệp từ URL về dest, có kiểm tra dung lượng."""
    print(f"  - Đang tải {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"    Đã tải xong: {dest.name} ({size_mb:.2f} MB)")


import struct
import zlib


def _extract_split_zip(data_dir: Path) -> Path:
    """Giải nén trực tiếp split-zip (data.z01, data.z02, data.zip) bằng Python thuần (zlib).

    Không phụ thuộc công cụ ngoài (`zip`/`unzip`/`7z`), tương thích Linux/Windows/macOS/Colab,
    đồng thời kiểm chứng kích thước giải nén và mã CRC32.
    """
    volumes = [data_dir / p for p in PARTS]
    for vol in volumes:
        if not vol.exists() or vol.stat().st_size == 0:
            raise FileNotFoundError(f"Thiếu hoặc rỗng phần nén bắt buộc: {vol}")

    # Dọn tệp tạm từ lần chạy cũ nếu có
    combined_path = data_dir / "data_combined.zip"
    extract_dir = data_dir / "_extracted"
    if combined_path.exists():
        combined_path.unlink()
    if extract_dir.exists():
        shutil.rmtree(extract_dir)

    print("  - Đang giải nén trực tiếp split-zip bằng Python thuần (zlib streaming)...")
    with volumes[0].open("rb") as f0:
        span_sig = f0.read(4)
        if span_sig != b"PK\x07\x08":
            raise ValueError(f"Chữ ký spanning không hợp lệ ở {volumes[0].name}: {span_sig!r}")
        lfh = f0.read(30)
        (
            lfh_sig,
            _ver,
            _flags,
            compress_method,
            _modtime,
            _moddate,
            expected_crc32,
            compress_size,
            uncompress_size,
            fname_len,
            extra_len,
        ) = struct.unpack("<4sHHHHHIIIHH", lfh)
        if lfh_sig != b"PK\x03\x04":
            raise ValueError(f"Local File Header không hợp lệ: {lfh_sig!r}")
        if compress_method != 8:
            raise ValueError(f"Phương thức nén không phải DEFLATE (8): {compress_method}")
        entry_name = f0.read(fname_len).decode("utf-8", errors="replace")
        _ = f0.read(extra_len)
        data_offset_vol0 = 4 + 30 + fname_len + extra_len
        print(
            f"    Tệp trong archive: '{entry_name}' | nén={compress_size:,} B | "
            f"gốc={uncompress_size:,} B | CRC32=0x{expected_crc32:08X}"
        )

    target_csv = data_dir / "data.csv"
    tmp_csv = data_dir / "data.csv.part"
    decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
    chunk_size = 1024 * 1024
    remaining = compress_size
    total_written = 0
    crc = 0

    with tmp_csv.open("wb") as out:
        for i, vol in enumerate(volumes):
            if remaining <= 0:
                break
            with vol.open("rb") as f:
                if i == 0:
                    f.seek(data_offset_vol0)
                while remaining > 0:
                    to_read = min(chunk_size, remaining)
                    comp_chunk = f.read(to_read)
                    if not comp_chunk:
                        break
                    remaining -= len(comp_chunk)
                    out_chunk = decompressor.decompress(comp_chunk)
                    if out_chunk:
                        out.write(out_chunk)
                        crc = zlib.crc32(out_chunk, crc)
                        total_written += len(out_chunk)

        tail = decompressor.flush()
        if tail:
            out.write(tail)
            crc = zlib.crc32(tail, crc)
            total_written += len(tail)

    if remaining != 0:
        raise IOError(f"Thiếu {remaining:,} byte dữ liệu nén khi đọc qua 3 phần archive!")
    if total_written != uncompress_size:
        raise ValueError(
            f"Kích thước giải nén không khớp: thực tế={total_written:,} B, kỳ vọng={uncompress_size:,} B"
        )
    actual_crc = crc & 0xFFFFFFFF
    if actual_crc != expected_crc32:
        raise ValueError(
            f"CRC32 không khớp: thực tế=0x{actual_crc:08X}, kỳ vọng=0x{expected_crc32:08X}"
        )

    tmp_csv.replace(target_csv)
    print(f"    Giải nén & kiểm chứng CRC32 thành công: {target_csv.name} ({total_written:,} bytes)")
    return target_csv


def write_metadata(csv_path: Path, download_date: str, metadata_path: Path) -> dict:
    """Tính kích thước, SHA-256 và lưu metadata cho README / truy vết."""
    size_bytes = csv_path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    sha256_hex = compute_sha256(csv_path)
    meta = {
        "dataset_name": "SGCC Electricity Theft Dataset",
        "source_url": "https://github.com/henryRDlab/ElectricityTheftDetection",
        "download_base_url": BASE_URL,
        "parts": list(PARTS),
        "download_date_utc": download_date,
        "local_path": str(csv_path.relative_to(REPO_ROOT)) if csv_path.is_relative_to(REPO_ROOT) else str(csv_path),
        "size_bytes": size_bytes,
        "size_mb": round(size_mb, 2),
        "sha256": sha256_hex,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n[Thông tin bộ dữ liệu SGCC]")
    print(f"  - Nguồn       : {meta['source_url']}")
    print(f"  - Ngày tải    : {meta['download_date_utc']}")
    print(f"  - Đường dẫn   : {csv_path}")
    print(f"  - Kích thước  : {size_bytes:,} bytes ({size_mb:.2f} MB)")
    print(f"  - SHA-256     : {sha256_hex}")
    print(f"  - Metadata    : {metadata_path}")
    return meta


def ensure_dataset(
    data_path: str | Path = DEFAULT_DATA_DIR / "data.csv",
    force: bool = False,
    keep_parts: bool = False,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> Path:
    """Đảm bảo tệp CSV SGCC sẵn sàng tại data_path; tự động tải nếu chưa có."""
    csv_path = Path(data_path).resolve()
    data_dir = csv_path.parent
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path(metadata_path).resolve()

    if csv_path.exists() and csv_path.stat().st_size > 0 and not force:
        print(f"[Dữ liệu] Đã tìm thấy tệp dữ liệu: {csv_path}")
        if meta_path.exists():
            try:
                old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                download_date = old_meta.get(
                    "download_date_utc", datetime.now(timezone.utc).strftime("%Y-%m-%d")
                )
            except Exception:
                download_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        else:
            download_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        write_metadata(csv_path, download_date, meta_path)
        return csv_path

    print("[Dữ liệu] Bắt đầu tải bộ dữ liệu SGCC (3 phần nén split zip)...")
    for part in PARTS:
        part_path = data_dir / part
        if force or not part_path.exists() or part_path.stat().st_size == 0:
            _download_file(BASE_URL + part, part_path)
        else:
            print(f"  - Đã có sẵn {part_path.name}, bỏ qua tải lại.")

    extracted_csv = _extract_split_zip(data_dir)
    if extracted_csv != csv_path:
        shutil.move(str(extracted_csv), str(csv_path))

    if not keep_parts:
        for part in PARTS:
            part_path = data_dir / part
            if part_path.exists():
                part_path.unlink()

    download_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    write_metadata(csv_path, download_date, meta_path)
    return csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tải và giải nén dữ liệu SGCC.")
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(DEFAULT_DATA_DIR / "data.csv"),
        help="Đường dẫn đầu ra cho tệp data.csv",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Tải lại và giải nén ngay cả khi data.csv đã tồn tại",
    )
    parser.add_argument(
        "--keep-parts",
        action="store_true",
        help="Giữ lại các tệp nén data.zip, data.z01, data.z02 sau khi giải nén",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ensure_dataset(data_path=args.data_path, force=args.force, keep_parts=args.keep_parts)
