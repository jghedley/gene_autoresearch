#!/usr/bin/env python3
"""Download supported perturbation datasets used by the project."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

H5AD_NAME = "perturb_processed.h5ad"
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
DATAVERSE_URL = "https://dataverse.harvard.edu/api/access/datafile/{file_id}"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    source_dataset: str
    file_id: str
    note: str

    @property
    def url(self) -> str:
        return DATAVERSE_URL.format(file_id=self.file_id)


DATASETS = {
    spec.name: spec
    for spec in (
        DatasetSpec(
            name="replogle_k562",
            source_dataset="replogle_k562_essential",
            file_id="7458695",
            note="Filtered essential-gene release used by original LLMpert.",
        ),
        DatasetSpec(
            name="replogle_rpe1",
            source_dataset="replogle_rpe1_essential",
            file_id="7458694",
            note="Filtered essential-gene release used by original LLMpert.",
        ),
        DatasetSpec(
            name="norman_k562",
            source_dataset="norman",
            file_id="6154020",
            note="Norman K562 release used by original LLMpert.",
        ),
    )
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        choices=tuple(DATASETS),
        help=(
            "Dataset to download. Repeat for multiple datasets. "
            "If omitted, all supported datasets are downloaded."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw"),
        help="Root directory in which dataset directories are installed.",
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing selected dataset directories.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.retries < 1:
        raise ValueError("--retries must be at least 1")

    names = _selected_dataset_names(args.dataset)
    for index, name in enumerate(names, start=1):
        print(f"[{index}/{len(names)}] {name}")
        install_dataset(
            DATASETS[name],
            data_dir=args.data_dir,
            retries=args.retries,
            timeout=args.timeout,
            force=args.force,
        )


def _selected_dataset_names(requested: list[str] | None) -> list[str]:
    if requested is None:
        return list(DATASETS)
    return list(dict.fromkeys(requested))


def install_dataset(
    spec: DatasetSpec,
    *,
    data_dir: Path,
    retries: int,
    timeout: float,
    force: bool,
) -> None:
    data_dir = data_dir.resolve()
    output_dir = data_dir / spec.name
    expected_file = output_dir / H5AD_NAME
    if expected_file.is_file() and not force:
        _validate_h5ad(expected_file)
        print(f"Dataset already exists: {expected_file}")
        return
    if output_dir.exists() and not force:
        raise FileExistsError(
            f"{output_dir} exists but does not contain a valid {H5AD_NAME}; "
            "inspect it or rerun with --force"
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{spec.name}-download-",
        dir=data_dir,
    ) as temporary:
        temporary_dir = Path(temporary)
        archive_path = temporary_dir / f"{spec.name}.zip"
        extracted_dir = temporary_dir / "extracted"

        _download(
            spec.url,
            archive_path,
            retries=retries,
            timeout=timeout,
        )
        source_dir = _extract_dataset(archive_path, extracted_dir)
        _validate_h5ad(source_dir / H5AD_NAME)

        staged_dir = temporary_dir / "installed"
        shutil.copytree(source_dir, staged_dir)
        _write_manifest(staged_dir, spec)

        if output_dir.exists():
            shutil.rmtree(output_dir)
        staged_dir.rename(output_dir)

    print(f"Installed {spec.name}: {expected_file}")
    print(spec.note)


def _download(
    url: str,
    destination: Path,
    *,
    retries: int,
    timeout: float,
) -> None:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "gene-prompt-autoresearch/0.1"},
    )
    for attempt in range(1, retries + 1):
        try:
            print(f"Downloading {url} (attempt {attempt}/{retries})")
            with urllib.request.urlopen(request, timeout=timeout) as response:
                total = _content_length(response.headers.get("Content-Length"))
                downloaded = 0
                next_report = 64 * 1024 * 1024
                with destination.open("wb") as handle:
                    while chunk := response.read(1024 * 1024):
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_report:
                            print(_progress_message(downloaded, total))
                            next_report += 64 * 1024 * 1024
            print(_progress_message(downloaded, total))
            return
        except Exception:
            destination.unlink(missing_ok=True)
            if attempt == retries:
                raise
            time.sleep(min(2 ** (attempt - 1), 8))


def _extract_dataset(archive: Path, destination: Path) -> Path:
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"Downloaded file is not a ZIP archive: {archive}")
    destination.mkdir(parents=True)
    with zipfile.ZipFile(archive) as payload:
        destination_root = destination.resolve()
        for member in payload.infolist():
            extracted_path = (destination / member.filename).resolve()
            if not extracted_path.is_relative_to(destination_root):
                raise ValueError(
                    f"Archive contains an unsafe path: {member.filename!r}"
                )
        payload.extractall(destination)

    candidates = list(destination.rglob(H5AD_NAME))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one {H5AD_NAME} in the archive, "
            f"found {len(candidates)}"
        )
    return candidates[0].parent


def _validate_h5ad(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as handle:
        signature = handle.read(len(HDF5_SIGNATURE))
    if signature != HDF5_SIGNATURE:
        raise ValueError(f"{path} does not have a valid HDF5 signature")


def _write_manifest(output_dir: Path, spec: DatasetSpec) -> None:
    manifest = asdict(spec)
    manifest["source_url"] = spec.url
    path = output_dir / "download_manifest.json"
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _content_length(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _progress_message(downloaded: int, total: int | None) -> str:
    downloaded_gib = downloaded / (1024**3)
    if total is None:
        return f"Downloaded {downloaded_gib:.2f} GiB"
    total_gib = total / (1024**3)
    return f"Downloaded {downloaded_gib:.2f}/{total_gib:.2f} GiB"


if __name__ == "__main__":
    main()
