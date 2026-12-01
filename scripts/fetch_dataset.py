#!/usr/bin/env python3
"""Download the UCI "Parkinsons" voice dataset (Little et al., 2007) into data/.

The data is not committed to the repository; run this once before training:

    python scripts/fetch_dataset.py

Source: https://archive.ics.uci.edu/dataset/174/parkinsons (CC BY 4.0)
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/"
FILES = {
    "parkinsons.data": "a36116c2deac07895b79ce97a2f99a1b3720ac4892995ff5c3b9ccb397ed2bc5",
    "parkinsons.names": "ac4f44495100d468feb566d1272b2070000507ec6a02ea64ff50b847784d7455",
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "parkinsons"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = DATA_DIR / name
        if not dest.exists():
            url = BASE_URL + name
            print(f"Downloading {url}")
            with urllib.request.urlopen(url, timeout=60) as resp:
                dest.write_bytes(resp.read())
        digest = sha256(dest)
        if expected is not None and digest != expected:
            print(f"SHA-256 mismatch for {dest}: {digest} != {expected}", file=sys.stderr)
            return 1
        print(f"{dest.relative_to(DATA_DIR.parent.parent)}  sha256={digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
