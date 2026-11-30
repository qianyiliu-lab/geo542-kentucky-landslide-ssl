"""Verify and install the versioned GEO542 data archives. Standard library only."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 8 * 1024 * 1024

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()

def verified(path, record):
    if not path.is_file() or path.stat().st_size != record["bytes"]:
        return False
    return sha256(path) == record["sha256"]

def find_download(name, folders):
    for folder in folders:
        path = folder / name
        if path.is_file():
            return path
    return None

def prepare_archive(record, folders, joined):
    existing = find_download(record["name"], folders)
    if existing:
        if not verified(existing, record):
            raise ValueError("Archive checksum mismatch: " + str(existing))
        return existing
    if not record.get("parts"):
        raise FileNotFoundError("Download required archive: " + record["name"])
    joined.mkdir(parents=True, exist_ok=True)
    target = joined / record["name"]
    if target.exists():
        if verified(target, record):
            return target
        raise ValueError("Existing assembled archive differs: " + str(target))
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=joined, prefix="assemble-", suffix=".partial", delete=False) as dst:
            temp = Path(dst.name)
            combined = hashlib.sha256()
            for part in record["parts"]:
                source = find_download(part["name"], folders)
                if source is None:
                    raise FileNotFoundError("Missing archive part: " + part["name"])
                if source.stat().st_size != part["bytes"]:
                    raise ValueError("Part size mismatch: " + part["name"])
                ph = hashlib.sha256()
                with source.open("rb") as src:
                    for block in iter(lambda: src.read(CHUNK), b""):
                        ph.update(block)
                        combined.update(block)
                        dst.write(block)
                if ph.hexdigest() != part["sha256"]:
                    raise ValueError("Part checksum mismatch: " + part["name"])
        if temp.stat().st_size != record["bytes"] or combined.hexdigest() != record["sha256"]:
            raise ValueError("Combined archive checksum mismatch")
        os.replace(temp, target)
        return target
    finally:
        if temp and temp.exists():
            temp.unlink()

def target_path(destination, relative):
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts or "\\" in relative or ":" in relative:
        raise ValueError("Unsafe archive path: " + relative)
    path = destination.joinpath(*rel.parts)
    try:
        path.resolve().relative_to(destination.resolve())
    except ValueError:
        raise ValueError("Path leaves destination: " + relative)
    for parent in [path, *path.parents]:
        if parent == destination.parent:
            break
        if parent.exists() and (parent.is_symlink() or bool(getattr(parent.lstat(), "st_file_attributes", 0) & 0x400)):
            raise ValueError("Refusing symlink or junction: " + str(parent))
    return path

def install(archive, record, destination):
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive entries")
        for item in record["files"]:
            member = item["archive_path"]
            target = target_path(destination, item["destination"])
            info = z.getinfo(member)
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive contains a symlink: " + member)
            if info.file_size != item["bytes"]:
                raise ValueError("Archive member size mismatch: " + member)
            if target.exists():
                if verified(target, item):
                    continue
                raise FileExistsError("Existing file differs; choose a clean destination: " + str(target))
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, prefix="install-", suffix=".partial", delete=False) as dst:
                    temp = Path(dst.name)
                    h = hashlib.sha256()
                    with z.open(info) as src:
                        for block in iter(lambda: src.read(CHUNK), b""):
                            h.update(block)
                            dst.write(block)
                if h.hexdigest() != item["sha256"]:
                    raise ValueError("Extracted file checksum mismatch: " + member)
                os.replace(temp, target)
            finally:
                if temp and temp.exists():
                    temp.unlink()
    print("Verified and installed:", record["name"])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, action="append", required=True, help="Folder containing downloaded archives/parts; repeat to search another folder.")
    parser.add_argument("--destination", type=Path, default=ROOT, help="Default: this repository root.")
    parser.add_argument("--with-reference", action="store_true", help="Also install optional original selected map models.")
    parser.add_argument("--verify-only", action="store_true", help="Check installed required files instead of installing.")
    args = parser.parse_args()
    catalog = json.loads((ROOT / "provenance/data_catalog.json").read_text("utf-8"))
    records = [r for r in catalog["archives"] if r["key"] != "reference" or args.with_reference]
    destination = args.destination.resolve()
    if args.verify_only:
        for record in records:
            for item in record["files"]:
                path = target_path(destination, item["destination"])
                if not verified(path, item):
                    raise ValueError("Missing or changed installed input: " + str(path))
        print("PASS: all selected data files match the recorded SHA-256 hashes.")
        return
    for record in records:
        archive = prepare_archive(record, args.downloads, args.downloads[0] / "assembled")
        install(archive, record, destination)
    print("PASS: data restore complete. Follow README.md for evaluation, training and mapping.")
if __name__ == "__main__":
    main()

