"""Execute reproducible stages from the repository root, with resumable stages."""

import argparse, subprocess, sys
from pathlib import Path

stages = ["download", "preprocess", "train", "evaluate", "cross", "explain", "figures", "analysis"]
p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["quick", "full"], default="quick")
p.add_argument("--skip-download", action="store_true")
p.add_argument("--from-stage", choices=stages, default="download")
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
commands = [
    (
        "download",
        [sys.executable, "-m", "src.download_data", "--embeddings", "--wordnet"],
    ),
    ("preprocess", [sys.executable, "-m", "src.preprocess", "--mode", a.mode]),
    ("train", [sys.executable, "-m", "src.train", "--mode", a.mode]),
    ("evaluate", [sys.executable, "-m", "src.evaluate"]),
    ("cross", [sys.executable, "-m", "src.cross_dataset"]),
    ("explain", [sys.executable, "-m", "src.explain"]),
    ("figures", [sys.executable, "scripts/generate_figures.py"]),
    ("analysis", [sys.executable, "scripts/additional_analysis.py"]),
]
for stage, cmd in commands:
    if stages.index(stage) < stages.index(a.from_stage) or (
        stage == "download" and a.skip_download
    ):
        continue
    print("RUN", stage, flush=True)
    subprocess.run(cmd, cwd=root, check=True)
