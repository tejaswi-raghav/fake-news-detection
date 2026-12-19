from pathlib import Path
import json, hashlib, os, yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
SEED = int(os.environ.get("FND_SEED", CONFIG["seed"]))


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            obj, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)
        )
    )


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def require(path):
    if not Path(path).exists():
        raise SystemExit(
            f"Missing {path}. Run python -m src.download_data, then python -m src.preprocess and python -m src.train as appropriate."
        )
