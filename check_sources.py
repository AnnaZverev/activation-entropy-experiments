"""Check local downloads against the SHA-256 values recorded on T4. No downloads."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(path, expected, size=None):
    if not path.is_file():
        raise FileNotFoundError(path)
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"{path}: wrong size")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path}: wrong SHA-256")
    print("OK", path.name, expected)


def main():
    info = json.loads((ROOT / "environment" / "runs.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*info["series"], "all"], default="all")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("vad_data"))
    parser.add_argument("--weights", type=Path, help="Also check both encoder checkpoints here")
    parser.add_argument("--archives-only", action="store_true", help="Skip the extracted CIFAR test batch")
    args = parser.parse_args()
    for ds, run in info["series"].items():
        if args.dataset not in ("all", ds):
            continue
        for name, spec in run["inputs"].items():
            base = args.data if ds == "cifar10" else args.cache
            if name == "test_batch":
                if args.archives_only:
                    continue
                base = base / "cifar-10-batches-py"
            check(base / name, spec["sha256"], spec["bytes"])
    if args.weights:
        for name, sha256 in info["weights_sha256"].items():
            check(args.weights / name, sha256)


if __name__ == "__main__":
    main()
