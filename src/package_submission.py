"""Build and verify the portable research archive."""

import argparse
from hashlib import sha256
import json
from os import link
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "Environmental_SCF/"
MANIFEST = "MANIFEST.sha256"
DEFAULT_ARCHIVE = Path("MATH4225_Environmental_SCF.zip")

DIRECTORIES = {
    "src": (
        "__init__.py", "aqhi_figures.py", "aqhi_forecast.py", "aqhi_windows.py", "audit_aqhi.py",
        "audit_data.py", "classification.py", "download_data.py", "experiment_diagnostics.py",
        "experiments.py", "modeling.py", "package_submission.py", "scf.py",
    ),
    "tests": ("test_aqhi_forecast.py", "test_experiments.py", "test_modeling.py", "test_scf.py"),
    "templates": ("offline_notebook.html.j2",),
    "data": ("sources.csv",),
    "data/river": (
        "historical_river_data_dictionary_en.pdf",
        *(f"river-historical-{year}-en.csv" for year in range(2015, 2026)),
    ),
    "data/air_quality": (
        "hk_aqhien_en.pdf",
        *(f"{year}{month:02d}_Eng.csv" for year in range(2022, 2025) for month in range(1, 13)),
    ),
    "results/river_classification": (
        "classification_settings.json", "classification_test.json", "validation_grid.csv",
        "feature_projectors.csv", "heldout_embeddings.csv", "river_embeddings.png", "predictor_inventory.csv",
    ),
    "results/noise_sensitivity": (
        "config.json", "noise_runs.csv", "noise_scf_checks.csv", "noise_summary.csv", "river_noise_sensitivity.png",
    ),
    "results/air_quality_forecasting": (
        "scf_convergence.png", "selected_scf_history.csv", "settings.json", "test.json", "test_confusions.png",
        "test_predictions.csv", "validation_compression.png", "validation_grid.csv", "validation_runtime.json",
        "validation_scf.csv", "validation_timings.csv",
    ),
    "results/convergence_analysis": ("river_scf_convergence.png", "river_scf_history.csv", "river_scf_reference.csv"),
    "results/paper_reproduction": ("example2_coefficients.csv", "example2_history.csv", "example2_quadratic_coefficients.png"),
}
FILES = sorted([
    "README.md", "main.ipynb", "demo.html", "requirements.txt",
    *(f"{directory}/{name}" for directory, names in DIRECTORIES.items() for name in names),
])


def manifest(contents):
    """Build the SHA-256 manifest with paths relative to the project root."""
    return "".join(f"{sha256(data).hexdigest()}  {name}\n" for name, data in contents.items()).encode()


def check_notebook(data):
    """Require ordered execution and saved outputs in each code cell."""
    cells = [cell for cell in json.loads(data)["cells"] if cell["cell_type"] == "code"]
    if not cells or any(
        cell["execution_count"] != number or not cell["outputs"]
        or any(output["output_type"] == "error" for output in cell["outputs"])
        for number, cell in enumerate(cells, 1)
    ):
        raise ValueError("The archived notebook needs a successful execution from a fresh kernel")


def verify(path, *, compare_extraction=True):
    """Check archive membership, CRCs, SHA-256 digests and the extracted copies."""
    with ZipFile(path) as archive:
        if archive.namelist() != [PREFIX + name for name in [*FILES, MANIFEST]]:
            raise ValueError("Unexpected archive membership or file order")
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"CRC check failed for {bad_member}")
        contents = {name: archive.read(PREFIX + name) for name in FILES}
        check_notebook(contents["main.ipynb"])
        if manifest(contents) != archive.read(PREFIX + MANIFEST):
            raise ValueError("SHA-256 manifest disagrees with the archive")
        if compare_extraction:
            for name, data in contents.items():
                if (ROOT / name).read_bytes() != data:
                    raise ValueError(f"The extracted file differs from its archived copy: {name}")
            if (ROOT / MANIFEST).read_bytes() != archive.read(PREFIX + MANIFEST):
                raise ValueError("The extracted manifest differs from its archived copy")
    return sha256(path.read_bytes()).hexdigest()


def build(path):
    """Write the declared files with stable ZIP metadata."""
    contents = {name: (ROOT / name).read_bytes() for name in FILES}
    check_notebook(contents["main.ipynb"])
    contents[MANIFEST] = manifest(contents)
    with NamedTemporaryFile(dir=path.parent, suffix=".zip") as temporary:
        with ZipFile(temporary.name, "w") as archive:
            for name, data in contents.items():
                info = ZipInfo(PREFIX + name, date_time=(2026, 11, 28, 0, 0, 0))
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        verify(Path(temporary.name), compare_extraction=False)
        link(temporary.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=DEFAULT_ARCHIVE)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        build(args.archive)
    checksum = verify(args.archive, compare_extraction=args.verify)
    print(f"{args.archive.name}: {len(FILES)} files and manifest, SHA-256 {checksum}")


if __name__ == "__main__":
    main()
