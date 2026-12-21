"""One workflow step = one script. Hydra overrides go after it, e.g.
    python scripts/prepare.py experiment=legal_compliance model.name_or_path=...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works even if `dapt` is not installed
import hydra

from dapt.prepare import prepare


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg):
    from dapt.utils import run_then_exit
    run_then_exit(prepare, cfg)


if __name__ == "__main__":
    main()
