"""One workflow step = one script. Hydra overrides go after it, e.g.
    python scripts/evaluate.py experiment=legal_compliance model.name_or_path=...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works even if `dapt` is not installed
import hydra

from dapt.evaluate import evaluate


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg):
    evaluate(cfg, cfg.eval.model_path)


if __name__ == "__main__":
    main()
