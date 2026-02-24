from __future__ import annotations

import csv
import gzip
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.request import urlopen

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"


@dataclass(frozen=True)
class DatasetSpec:
    id: int
    name: str
    url: str
    archive_name: str
    member_name: str
    raw_filename: str
    loader: Callable[[Path], tuple[np.ndarray, np.ndarray]]


def _clean_value(value: str) -> str:
    stripped = value.strip()
    if stripped in {"", "?"}:
        return "0"
    return stripped


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    with urlopen(url) as response, dest.open("wb") as fh:
        shutil.copyfileobj(response, fh)


def _extract_member(archive_path: Path, member: str, target_path: Path) -> None:
    with zipfile.ZipFile(archive_path) as zf:
        if member not in zf.namelist():
            raise FileNotFoundError(f"Archive {archive_path} does not contain {member}")
        with zf.open(member) as src, target_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)


def _ensure_raw_file(spec: DatasetSpec, *, force_download: bool) -> Path:
    dataset_dir = DATA_ROOT / spec.name
    raw_dir = dataset_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    archive_path = raw_dir / spec.archive_name
    raw_path = raw_dir / spec.raw_filename

    need_download = force_download or not raw_path.exists()
    if not archive_path.exists():
        need_download = True

    if need_download:
        _download_file(spec.url, archive_path)
        print(f"Extracting {spec.member_name} -> {raw_path}")
        _extract_member(archive_path, spec.member_name, raw_path)
    elif not raw_path.exists():
        print(f"Extracting cached archive {archive_path} -> {raw_path}")
        _extract_member(archive_path, spec.member_name, raw_path)

    return raw_path


def _load_mocap(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    features: list[list[float]] = []
    labels: list[int] = []

    with csv_path.open(newline="") as fh:
        reader = csv.reader(fh)
        for row_idx, row in enumerate(reader, start=1):
            if not row:
                continue
            cleaned = [_clean_value(cell) for cell in row]
            try:
                numeric = [float(value) for value in cleaned]
            except ValueError:
                # Header row encountered
                if row_idx == 1:
                    continue
                raise

            if len(numeric) < 2:
                continue

            label = int(numeric[0])
            if label == 0:
                continue

            labels.append(label - 1)
            features.append(numeric[1:])

    if not features:
        raise RuntimeError(f"No Mocap samples parsed from {csv_path}")

    return np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def _load_drive(txt_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(txt_path, dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]

    features = data[:, :-1]
    labels = data[:, -1].astype(np.int64) - 1
    if labels.min() < 0:
        raise RuntimeError("Sensorless Drive labels dipped below zero after shifting")

    return features, labels


def _load_miniboone(txt_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(txt_path, dtype=np.float64, skiprows=1)
    if data.ndim == 1:
        data = data[None, :]

    n_signal = 36499
    if data.shape[0] < n_signal:
        raise RuntimeError(
            f"MiniBooNE file {txt_path} contains fewer than {n_signal} rows"
        )

    labels = np.zeros(data.shape[0], dtype=np.int64)
    labels[n_signal:] = 1
    return data, labels


def _load_susy(gz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with gzip.open(gz_path, "rt") as fh:
        data = np.loadtxt(fh, delimiter=",", dtype=np.float32)

    if data.ndim == 1:
        data = data[None, :]

    if data.shape[1] < 2:
        raise RuntimeError(
            f"SUSY file {gz_path} does not contain expected label + feature columns"
        )

    labels = data[:, 0].astype(np.int64)
    features = data[:, 1:].astype(np.float64)
    return features, labels


def _load_new_thyroid(txt_path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(txt_path, delimiter=",", dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]

    if data.shape[1] < 2:
        raise RuntimeError(
            f"New-thyroid file {txt_path} does not contain label + feature columns"
        )

    labels = data[:, 0].astype(np.int64) - 1
    if labels.min() < 0:
        raise RuntimeError("New-thyroid labels dipped below 1 after shifting")

    features = data[:, 1:].astype(np.float64)
    return features, labels


DATASET_SPECS: dict[int, DatasetSpec] = {
    102: DatasetSpec(
        id=102,
        name="new_thyroid",
        url="https://archive.ics.uci.edu/static/public/102/thyroid+disease.zip",
        archive_name="thyroid_disease.zip",
        member_name="new-thyroid.data",
        raw_filename="new-thyroid.data",
        loader=_load_new_thyroid,
    ),
    391: DatasetSpec(
        id=391,
        name="mocap_hand_postures",
        url="https://archive.ics.uci.edu/static/public/391/mocap+hand+postures.zip",
        archive_name="mocap_hand_postures.zip",
        member_name="allUsers.lcl.csv",
        raw_filename="allUsers.lcl.csv",
        loader=_load_mocap,
    ),
    325: DatasetSpec(
        id=325,
        name="sensorless_drive_diagnosis",
        url="https://archive.ics.uci.edu/static/public/325/dataset+for+sensorless+drive+diagnosis.zip",
        archive_name="sensorless_drive_diagnosis.zip",
        member_name="Sensorless_drive_diagnosis.txt",
        raw_filename="Sensorless_drive_diagnosis.txt",
        loader=_load_drive,
    ),
    199: DatasetSpec(
        id=199,
        name="miniboone_particle_identification",
        url="https://archive.ics.uci.edu/static/public/199/miniboone+particle+identification.zip",
        archive_name="miniboone_particle_identification.zip",
        member_name="MiniBooNE_PID.txt",
        raw_filename="MiniBooNE_PID.txt",
        loader=_load_miniboone,
    ),
    279: DatasetSpec(
        id=279,
        name="susy",
        url="https://archive.ics.uci.edu/static/public/279/susy.zip",
        archive_name="susy.zip",
        member_name="SUSY.csv.gz",
        raw_filename="SUSY.csv.gz",
        loader=_load_susy,
    ),
}


def load_local_uci_dataset(
    *, id: int, force_download: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure the dataset is cached locally and return (features, labels)."""

    try:
        spec = DATASET_SPECS[id]
    except KeyError as exc:  # pragma: no cover - guard for unsupported ids
        raise ValueError(
            f"Dataset id {id} is not supported. Choose from {sorted(DATASET_SPECS)}"
        ) from exc

    raw_file = _ensure_raw_file(spec, force_download=force_download)
    features, labels = spec.loader(raw_file)
    return features, labels
