#!/usr/bin/env python3
"""Validate the notebook suite and optionally execute it without enabling model work."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = (
    "00_environment_setup",
    "01_dataset_exploration",
    "02_dataset_cleaning",
    "03_benchmark_construction",
    "04_qwen_inference",
    "05_gemma_inference",
    "06_internvl_inference",
    "07_cross_lingual_evaluation",
    "08_linguistic_robustness",
    "09_statistical_analysis",
    "10_error_analysis",
    "11_publication_figures",
    "12_end_to_end_pipeline",
    "13_gpu_bilingual_pilot",
    "14_gpu_confirmatory_focused",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", type=Path, help="Write executed copies to this directory")
    parser.add_argument("--only", nargs="+", choices=NOTEBOOKS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HAUSAVISION_ROOT", str(root))
    if args.execute is not None:
        os.environ.pop("HAUSAVISION_RUN_MODELS", None)
        os.environ.pop("HAUSAVISION_PREPARE", None)
        os.environ.pop("HAUSAVISION_PILOT_SETUP", None)
        args.execute.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary:
        return _check(args.only or NOTEBOOKS, root, args.execute, Path(temporary))


def _check(names: tuple[str, ...] | list[str], root: Path, execute: Path | None, temporary: Path) -> int:
    kernel_name = "hausavision-validation"
    if execute is not None:
        kernel = temporary / "kernels" / kernel_name
        kernel.mkdir(parents=True)
        (kernel / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "HausaVision validation", "language": "python",
        }), encoding="utf-8")
        os.environ["JUPYTER_PATH"] = os.pathsep.join(filter(None, (str(temporary), os.environ.get("JUPYTER_PATH"))))
    for name in names:
        path = root / "notebooks" / f"{name}.ipynb"
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        if not cells:
            raise ValueError(f"No executable code cells in {name}")
        for index, cell in enumerate(cells, 1):
            compile(cell.source, f"{path.name} code cell {index}", "exec")
        if execute is not None:
            NotebookClient(
                notebook,
                kernel_name=kernel_name,
                timeout=240,
                resources={"metadata": {"path": str(root)}},
            ).execute()
            nbformat.write(notebook, execute / path.name)
        print(f"{'Executed and validated' if execute else 'Validated'} {path.name} ({len(cells)} code cells)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
