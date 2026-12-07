#!/usr/bin/env python3
"""Stage 1 acquisition and Stage 2 verification of raw calibration sources.

Stage 1 (run once, online):  ``python fetch_sources.py --fetch``
    Downloads every ``"method": "http"`` source in ``data/sources.json`` into
    ``data/raw_sources/<id>/<filename>`` and records URL, retrieval time,
    HTTP Last-Modified, size and SHA-256 in ``data/raw_sources/manifest.json``.
    Files placed by hand for ``"method": "manual"`` sources are registered
    (hashed) in the same pass.  ``"method": "blocked"`` sources are skipped.

Stage 2 gate (offline):      ``python fetch_sources.py --verify``
    Re-hashes every archived file and fails if any digest, size or file
    differs from the manifest.  Calibration code must call
    :func:`verify_manifest` before reading any raw file.

``python fetch_sources.py`` with no flag prints the acquisition plan and makes
no network requests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "data" / "sources.json"
RAW = ROOT / "data" / "raw_sources"
MANIFEST = RAW / "manifest.json"
USER_AGENT = "htgl-workload-calibration/1.0 (research data archival; python-urllib)"
CHUNK = 1 << 20


class SourceError(RuntimeError):
    pass


def load_sources() -> list[dict]:
    spec = json.loads(SOURCES.read_text(encoding="utf-8"))
    ids = [s["id"] for s in spec["sources"]]
    if len(ids) != len(set(ids)):
        raise SourceError("Duplicate source id in data/sources.json")
    for source in spec["sources"]:
        if source["method"] not in {"http", "manual", "blocked"}:
            raise SourceError(f"{source['id']}: unknown method {source['method']!r}")
    return spec["sources"]


def target_path(source: dict) -> Path:
    return RAW / source["id"] / source["filename"]


def sha256_file(path: Path) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def download(source: dict) -> dict:
    path = target_path(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    headers = {"User-Agent": USER_AGENT, **source.get("headers", {})}
    request = urllib.request.Request(source["url"], headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
        last_modified = response.headers.get("Last-Modified")
        final_url = response.geturl()
        encoding = (response.headers.get("Content-Encoding") or "identity").lower()
        if encoding not in {"identity", "gzip"}:
            raise SourceError(f"{source['id']}: unsupported Content-Encoding {encoding!r}")
        # Some hosts (e.g. data.elhub.no) gzip the transfer; store the decoded payload.
        inflater = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding == "gzip" else None
        while block := response.read(CHUNK):
            out.write(inflater.decompress(block) if inflater else block)
        if inflater:
            out.write(inflater.flush())
    partial.replace(path)
    digest, size = sha256_file(path)
    expected = source.get("expected_bytes")
    if expected is not None and expected != size and encoding == "identity":
        print(f"  note: {source['id']} size {size} differs from planned {expected} "
              "(the publisher may have updated the file)")
    return {
        "id": source["id"],
        "method": "http",
        "url": source["url"],
        "final_url": final_url,
        "path": path.relative_to(ROOT).as_posix(),
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "http_last_modified": last_modified,
        "transfer_encoding": encoding,
        "bytes": size,
        "sha256": digest,
        "licence": source.get("licence"),
    }


def register_manual(source: dict) -> dict | None:
    path = target_path(source)
    if not path.exists():
        return None
    digest, size = sha256_file(path)
    return {
        "id": source["id"],
        "method": "manual",
        "url": source["url"],
        "path": path.relative_to(ROOT).as_posix(),
        "registered_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bytes": size,
        "sha256": digest,
        "licence": source.get("licence"),
    }


def read_manifest() -> dict:
    if not MANIFEST.exists():
        return {"schema_version": 1, "entries": {}}
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def write_manifest(manifest: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_manifest(required: list[str] | None = None) -> dict:
    """Fail-closed Stage 2 gate. Returns the manifest when every digest matches."""

    manifest = read_manifest()
    entries = manifest["entries"]
    missing = [i for i in (required or []) if i not in entries]
    if missing:
        raise SourceError(f"Sources not archived: {', '.join(missing)}")
    for source_id, entry in entries.items():
        path = ROOT / entry["path"]
        if not path.exists():
            raise SourceError(f"{source_id}: archived file missing at {entry['path']}")
        digest, size = sha256_file(path)
        if digest != entry["sha256"] or size != entry["bytes"]:
            raise SourceError(f"{source_id}: digest or size differs from manifest")
    return manifest


def print_plan(sources: list[dict]) -> None:
    manifest = read_manifest()["entries"]
    total = 0
    print(f"{'id':34} {'method':8} {'planned size':>14}  status")
    for source in sources:
        size = source.get("expected_bytes")
        if source["method"] == "http" and size:
            total += size
        status = "archived" if source["id"] in manifest else (
            "file present" if target_path(source).exists() else "not yet")
        shown = f"{size:,} B" if size else "-"
        print(f"{source['id']:34} {source['method']:8} {shown:>14}  {status}")
    print(f"\nPlanned HTTP download total: {total / 1e6:.1f} MB")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="Download HTTP sources, register manual ones.")
    mode.add_argument("--verify", action="store_true", help="Offline digest verification (Stage 2 gate).")
    parser.add_argument("--only", nargs="+", help="Restrict --fetch to these source ids.")
    parser.add_argument("--refresh", action="store_true", help="Re-download sources already archived.")
    args = parser.parse_args(argv)
    try:
        sources = load_sources()
        if args.verify:
            manifest = verify_manifest()
            print(f"Verified {len(manifest['entries'])} archived source files against the manifest.")
            return 0
        if not args.fetch:
            print_plan(sources)
            return 0
        manifest = read_manifest()
        for source in sources:
            if args.only and source["id"] not in args.only:
                continue
            if source["method"] == "blocked":
                print(f"skip   {source['id']}: blocked ({source.get('notes', '')[:70]})")
                continue
            if source["id"] in manifest["entries"] and not args.refresh:
                print(f"keep   {source['id']}: already archived")
                continue
            if source["method"] == "http":
                print(f"fetch  {source['id']}")
                manifest["entries"][source["id"]] = download(source)
            else:
                entry = register_manual(source)
                if entry is None:
                    print(f"manual {source['id']}: place file at {target_path(source).relative_to(ROOT)}")
                    continue
                print(f"hash   {source['id']}: manual file registered")
                manifest["entries"][source["id"]] = entry
            write_manifest(manifest)
        return 0
    except (SourceError, OSError) as error:
        sys.stderr.write(f"fetch_sources: FAILED: {error}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
