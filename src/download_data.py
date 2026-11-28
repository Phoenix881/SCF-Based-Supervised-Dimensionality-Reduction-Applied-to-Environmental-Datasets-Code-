"""Fetch the official EPD English CSVs and dictionary without changing raw bytes."""

import csv
import hashlib
from io import StringIO
from os import link
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "river"
BASE_URL = "https://cd.epic.epd.gov.hk/riverpsi/"
YEARS = range(2015, 2026)
DICTIONARY = "historical_river_data_dictionary_en.pdf"


def csv_name(year):
    """Return the filename published for this sampling year."""
    return f"river-historical-{year}-en.csv"


def validate_download(filename, content):
    """Reject obvious error pages before saving a response."""
    if filename == DICTIONARY:
        if not content.startswith(b"%PDF-"):
            raise ValueError(f"Expected a PDF for {filename}")
        return

    reader = csv.reader(StringIO(content.decode("utf-8-sig")))
    header = next(reader, [])
    if header[:3] != ["Water Control Zone", "River", "Station"] or not next(reader, None):
        raise ValueError(f"Expected an EPD CSV with data for {filename}")


def download(filename, relative_url):
    """Save a validated response atomically or verify an existing local file."""
    path = RAW_DIR / filename
    if path.exists():
        action = "kept"
    else:
        request = Request(BASE_URL + relative_url, headers={"User-Agent": "river-scf data audit"})
        with urlopen(request, timeout=45) as response:
            content = response.read()
        validate_download(filename, content)
        with NamedTemporaryFile(dir=RAW_DIR, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            try:
                temporary.write(content)
                temporary.close()
                link(temporary_path, path)  # Publish only if the raw path is still absent.
                action = "saved"
            except FileExistsError:
                action = "kept"
            finally:
                temporary_path.unlink()

    content = path.read_bytes()
    validate_download(filename, content)
    print(f"{action} {filename}  {len(content):,} bytes  sha256 {hashlib.sha256(content).hexdigest()}")


def main():
    """Fetch the annual river snapshot from the official catalog."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        name = csv_name(year)
        download(name, f"en/riverhistorical/{name}")
    download(DICTIONARY, DICTIONARY)


if __name__ == "__main__":
    main()
