"""Fetch only official GQA balanced train/val questions plus VG image metadata.

The official GQA questions ZIP is accessed by HTTP Range; its unrelated
members and the 20 GB image ZIP are not downloaded. Selected images are fetched
later by prepare_gqa.py from the URLs in Visual Genome image_data.json.zip.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path

import requests

from gqa_remote_zip import HTTPRangeReader


ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("VQA_GQA_ROOT", ROOT / "data" / "gqa")).expanduser().resolve()
QUESTIONS_URL = "https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip"
IMAGE_META_URL = "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/image_data.json.zip"
MEMBERS = ("train_balanced_questions.json", "val_balanced_questions.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_member(archive: zipfile.ZipFile, name: str, destination: Path) -> dict:
    info = archive.getinfo(name)
    if destination.is_file() and destination.stat().st_size == info.file_size:
        print(f"Using cached {destination.name} ({info.file_size:,} bytes)", flush=True)
        return {"name": name, "bytes": info.file_size,
                "sha256": sha256_file(destination),
                "zip_crc32": f"{info.CRC:08x}"}
    partial = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    total = 0
    with archive.open(info) as source, partial.open("wb") as target:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            target.write(chunk)
            digest.update(chunk)
            total += len(chunk)
            if total % (100 << 20) < (1 << 20):
                print(f"  {name}: {total / (1 << 20):.0f} MiB extracted", flush=True)
    if total != info.file_size:
        raise OSError(f"Incomplete extraction of {name}: {total} vs {info.file_size}")
    partial.replace(destination)
    print(f"Saved {name}: {total:,} bytes", flush=True)
    return {"name": name, "bytes": total, "sha256": digest.hexdigest(),
            "zip_crc32": f"{info.CRC:08x}"}


def download_image_metadata(destination: Path) -> dict:
    if not destination.is_file():
        partial = destination.with_suffix(destination.suffix + ".part")
        with requests.get(IMAGE_META_URL, timeout=90, stream=True) as response:
            response.raise_for_status()
            with partial.open("wb") as target:
                for chunk in response.iter_content(1 << 20):
                    if chunk:
                        target.write(chunk)
        partial.replace(destination)
    with zipfile.ZipFile(destination) as archive:
        if len(archive.namelist()) != 1:
            raise ValueError("Unexpected Visual Genome metadata ZIP contents")
        with archive.open(archive.namelist()[0]) as source:
            if source.read(1) != b"[":
                raise ValueError("Visual Genome image metadata is not a JSON array")
    return {"url": IMAGE_META_URL, "bytes": destination.stat().st_size,
            "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    args = parser.parse_args()
    root = args.data_root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with HTTPRangeReader(QUESTIONS_URL) as remote, zipfile.ZipFile(remote) as archive:
        members = [extract_member(archive, name, root / name) for name in MEMBERS]
    metadata = download_image_metadata(root / "image_data.json.zip")
    source_record = {"questions_url": QUESTIONS_URL, "members": members,
                     "visual_genome_image_metadata": metadata}
    (root / "source_record.json").write_text(
        json.dumps(source_record, indent=2), encoding="utf-8", newline="\n",
    )
    print("Source metadata recorded in source_record.json", flush=True)


if __name__ == "__main__":
    main()
