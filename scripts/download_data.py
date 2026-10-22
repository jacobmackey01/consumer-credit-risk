"""Download the pinned Bondora loan snapshot into data/raw/ and verify it.

    python scripts/download_data.py

The file is Bondora's own public LoanData.zip as archived by the Internet
Archive on 2018-08-25 (Bondora's live reports page is offline). No account or
login is needed. The SHA-256 of the zip is pinned in config.py; a mismatch
stops the build rather than silently using different data.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from credit_risk import config  # noqa: E402
from credit_risk.features import COLUMN_AUDIT  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, attempts: int = 4) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "consumer-credit-risk research script"})
    for i in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(req, timeout=300) as r, dest.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            return
        except OSError as e:  # the archive is occasionally slow; retry with backoff
            if i == attempts:
                raise
            print(f"  attempt {i} failed ({e}); retrying")
            time.sleep(10 * i)


def main() -> None:
    raw = config.RAW_DIR
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / config.ZIP_NAME
    if not zpath.exists() or sha256(zpath) != config.ZIP_SHA256:
        print(f"downloading {config.DOWNLOAD_URL}")
        tmp = zpath.with_suffix(".part")
        fetch(config.DOWNLOAD_URL, tmp)
        tmp.replace(zpath)
    digest = sha256(zpath)
    if digest != config.ZIP_SHA256:
        sys.exit(f"checksum mismatch: got {digest}, expected {config.ZIP_SHA256}")
    with zipfile.ZipFile(zpath) as z:
        if z.namelist() != [config.CSV_NAME]:
            sys.exit(f"unexpected archive contents: {z.namelist()}")
        z.extract(config.CSV_NAME, raw)
    with (raw / config.CSV_NAME).open("rb") as f:
        header = [c.strip('"') for c in f.readline().decode().strip().split(",")]
        rows = sum(1 for _ in f)
    if set(header) != set(COLUMN_AUDIT):
        sys.exit(f"columns differ from the leakage audit: {set(header) ^ set(COLUMN_AUDIT)}")
    if rows != config.EXPECTED_ROWS:
        sys.exit(f"expected {config.EXPECTED_ROWS} loans, found {rows}")
    meta = {
        "source": config.SOURCE_URL,
        "archived_copy": config.DOWNLOAD_URL,
        "snapshot_timestamp": config.SNAPSHOT_TIMESTAMP,
        "zip_sha256": digest,
        "rows": rows,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (raw / "SOURCE.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"ok: {rows} loans, sha256 {digest[:12]}..., in {raw}")


if __name__ == "__main__":
    main()
