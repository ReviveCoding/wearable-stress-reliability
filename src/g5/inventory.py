"""Read-only verification of an archived file inventory and an optional local kit."""

import argparse
import hashlib
import json
import sys
from pathlib import Path, PureWindowsPath


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def relative_file(root, name):
    # Historical pointers use both Windows and POSIX separators.
    relative = PureWindowsPath(name)
    if relative.anchor or not relative.parts or ".." in relative.parts:
        raise ValueError(f"expected a relative path: {name!r}")
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"relative path escapes its root: {name!r}")
    return path


def read_assets(root):
    pointers = read_json(root / "external_assets" / "PUBLIC_DATA_POINTERS.json")
    reference = relative_file(root, pointers["reproduction_kit_reference"])
    return pointers["datasets"], read_json(reference)


def verify_inventory(root, receipt):
    manifest = (root / "SHA256SUMS.txt").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != receipt["sha256_manifest"]:
        raise ValueError(f"manifest SHA-256 mismatch in {root}")

    seen = set()
    total = 0
    for line in manifest.decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = relative_file(root, name)
        if path in seen:
            raise ValueError(f"duplicate inventory entry: {name}")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"file SHA-256 mismatch: {name}")
        seen.add(path)
        total += len(content)
    if (len(seen), total) != (receipt["files"], receipt["bytes"]):
        raise ValueError(f"inventory count or byte total mismatch in {root}")
    return len(seen), total


def verify_kit(path, reference):
    if path.stat().st_size != reference["size_bytes"]:
        raise ValueError("kit size mismatch")
    digest = hashlib.sha256()
    with path.open("rb") as archive:
        for chunk in iter(lambda: archive.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != reference["sha256"]:
        raise ValueError("kit SHA-256 mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--copy", type=Path, help="verify a second copy against the same manifest")
    parser.add_argument("--public-data", type=Path, help="directory containing the listed datasets")
    parser.add_argument("--kit", type=Path, help="verify this local archive by size and SHA-256")
    args = parser.parse_args()
    receipt = read_json(args.workspace / "WORKSPACE_RECEIPT.json")
    count, size = verify_inventory(args.workspace, receipt)
    print(f"file inventory: verified ({count} files, {size} bytes)")
    datasets, reference = read_assets(args.workspace)

    errors = []
    if args.copy:
        try:
            verify_inventory(args.copy, receipt)
            print("workspace copy: verified (listed files)")
        except (OSError, ValueError) as exc:
            errors.append(f"workspace copy: {exc}")

    if args.public_data:
        public = args.public_data
        missing = []
        for name in datasets:
            folder = relative_file(public, name)
            if not folder.is_dir() or not any(p.is_file() for p in folder.iterdir()):
                missing.append(name)
        print(
            f"public dataset directories: {len(datasets) - len(missing)}/{len(datasets)} with files"
        )
        if missing:
            errors.append("public dataset directories missing files: " + ", ".join(missing))

    if args.kit is None:
        print("reproduction kit: not checked (supply --kit to verify a local file)")
    else:
        try:
            verify_kit(args.kit, reference)
            print("reproduction kit: verified (size and SHA-256)")
        except (OSError, ValueError) as exc:
            errors.append(f"reproduction kit: {exc}")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"inventory verification failed: {exc}")
