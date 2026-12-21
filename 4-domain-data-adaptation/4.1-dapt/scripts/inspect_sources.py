"""One workflow step = one script. Hydra overrides go after it, e.g.
    python scripts/inspect_sources.py experiment=legal_compliance
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works even if `dapt` is not installed
import hydra


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg):
    from dapt.inspect_sources import inspect
    from dapt.utils import run_then_exit
    run_then_exit(inspect, cfg, cfg.get("inspect_docs", 25))


if __name__ == "__main__":
    main()
