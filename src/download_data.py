"""Download the UCI Student Performance dataset from the official source.

Usage:  python -m src.download_data

The zip is fetched from the UCI Machine Learning Repository
(dataset 320, DOI 10.24432/C5TG7T, CC BY 4.0) and the two CSVs are
extracted into data/raw/. Raw data is git-ignored on purpose: the
repository documents how to obtain it instead of redistributing it.
"""

import hashlib
import io
import urllib.request
import zipfile

from .config import DATA_RAW_DIR

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
EXPECTED_FILES = ["student-por.csv", "student-mat.csv"]


def main() -> None:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {UCI_ZIP_URL} ...")
    with urllib.request.urlopen(UCI_ZIP_URL) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    print(f"Downloaded {len(payload)} bytes, sha256={digest}")

    # The UCI download wraps the real archive: the outer zip contains
    # an inner student.zip, which contains the CSVs. Unwrap one level
    # of nesting if the CSVs are not at the top level.
    archive = zipfile.ZipFile(io.BytesIO(payload))
    if not any(name.endswith(".csv") for name in archive.namelist()):
        inner = [n for n in archive.namelist() if n.endswith(".zip")]
        if not inner:
            raise RuntimeError(f"No CSVs or inner zip in archive: {archive.namelist()}")
        archive = zipfile.ZipFile(io.BytesIO(archive.read(inner[0])))

    names = archive.namelist()
    for filename in EXPECTED_FILES:
        # The CSVs may sit at the top level or inside a folder.
        match = [n for n in names if n.endswith(filename)]
        if not match:
            raise RuntimeError(f"{filename} not found in archive: {names}")
        target = DATA_RAW_DIR / filename
        target.write_bytes(archive.read(match[0]))
        print(f"Wrote {target} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
