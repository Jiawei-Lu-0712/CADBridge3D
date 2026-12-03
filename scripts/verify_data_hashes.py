#!/usr/bin/env python3
"""Verify the CADBridge3D dataset included under data/."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


EXPECTED = {
    "vr_frame/cad/cad_mesh.ply": "722ca518416aa47b6e34f7bea4dfc2c8b9f1964d4e0f6d015f6d6ac0805403a6",
    "vr_frame/cad/cad_template_poisson_r0.5mm.pcd": "1cc48b2ae9d6c9990b7901611a70c6e30df796b050be162cc7c834bfaf8ad2ac",
    "vr_frame/preprocessed/left_cleaned.pcd": "b4afcb88cf5b2f424984577505899a823806947a60918e7d483361947c484ec6",
    "vr_frame/preprocessed/middle_cleaned.pcd": "467397de8c0e7c0e325ff6d6ae943ae09ec1cc22e909ad70314b971dc076e42c",
    "vr_frame/preprocessed/right_cleaned.pcd": "e02718acb81b1ef6767d5cee555e24f0d3cc59af9530d866ab9ce92d72506e47",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "data_root",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
        help="dataset root (default: repository data/ directory)",
    )
    args = parser.parse_args()

    failures = 0
    for relative, expected in EXPECTED.items():
        path = args.data_root / Path(relative)
        if not path.is_file():
            print(f"MISSING  {relative}")
            failures += 1
            continue
        actual = sha256(path)
        if actual != expected:
            print(f"FAILED   {relative}\n  expected {expected}\n  actual   {actual}")
            failures += 1
        else:
            print(f"OK       {relative}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
