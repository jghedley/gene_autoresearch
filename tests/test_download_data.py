from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "download_data.py"
SPEC = importlib.util.spec_from_file_location("download_data", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
download = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = download
SPEC.loader.exec_module(download)


def test_no_selection_means_all_datasets() -> None:
    assert download._selected_dataset_names(None) == [
        "replogle_k562",
        "replogle_rpe1",
        "norman_k562",
    ]


def test_selection_is_deduplicated_in_requested_order() -> None:
    assert download._selected_dataset_names(
        ["norman_k562", "replogle_k562", "norman_k562"]
    ) == ["norman_k562", "replogle_k562"]


def test_extracts_nested_h5ad(tmp_path: Path) -> None:
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as payload:
        payload.writestr(
            "dataset/perturb_processed.h5ad",
            download.HDF5_SIGNATURE + b"test",
        )
        payload.writestr("dataset/metadata.txt", "test")

    source = download._extract_dataset(archive, tmp_path / "extracted")
    assert source.name == "dataset"
    download._validate_h5ad(source / download.H5AD_NAME)


def test_rejects_archive_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as payload:
        payload.writestr("../perturb_processed.h5ad", download.HDF5_SIGNATURE)

    try:
        download._extract_dataset(archive, tmp_path / "extracted")
    except ValueError as error:
        assert "unsafe path" in str(error)
    else:
        raise AssertionError("Expected unsafe archive path to be rejected")
