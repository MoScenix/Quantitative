from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_PROJECT_INPUT = (
    "/kaggle/input/datasets/moscenix/project-folder-single-layer-network/Quantitative"
)
DEFAULT_WORKDIR = "/kaggle/working/Quantitative"
DEFAULT_MARKET_DATA = (
    "/kaggle/input/datasets/jacksaleeby/s-and-p500-historical-data/"
    "SP500_Historical_Data.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-input", default=DEFAULT_PROJECT_INPUT)
    parser.add_argument("--workdir", default=DEFAULT_WORKDIR)
    parser.add_argument("--data-path", default=DEFAULT_MARKET_DATA)
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--skip-train", action="store_true")
    args, _ = parser.parse_known_args()
    return args


def copy_project(project_input: Path, workdir: Path) -> None:
    if not project_input.exists():
        raise FileNotFoundError(f"project input not found: {project_input}")

    if workdir.exists():
        shutil.rmtree(workdir)
    shutil.copytree(project_input, workdir)
    print(f"project copied: {project_input} -> {workdir}")


def patch_config(config_path: Path, data_path: Path) -> None:
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"market data not found: {data_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    cfg.setdefault("dataset", {})
    cfg["dataset"]["path"] = str(data_path)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    print(f"config data path: {data_path}")


def train(workdir: Path, config: str) -> None:
    command = [sys.executable, "-m", "src.train", "--config", config]
    print("train command:", " ".join(command))
    subprocess.run(command, cwd=workdir, check=True)


def main() -> None:
    args = parse_args()
    project_input = Path(args.project_input)
    workdir = Path(args.workdir)
    data_path = Path(args.data_path)

    copy_project(project_input, workdir)
    patch_config(workdir / args.config, data_path)

    if args.skip_train:
        print(f"ready: {workdir}")
        return

    train(workdir, args.config)


if __name__ == "__main__":
    main()
