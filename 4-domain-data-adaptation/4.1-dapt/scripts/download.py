"""One workflow step = one script. Hydra overrides go after it, e.g.
    python scripts/download.py experiment=legal_compliance
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works even if `dapt` is not installed
import hydra


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg):
    from dapt.download import download_all, summarize
    results = download_all(cfg.download, cfg.download_dir, min_interval=cfg.download_min_interval,
                           user_agent=cfg.download_user_agent, retries=cfg.download_retries,
                           backoff=cfg.download_backoff, timeout=cfg.download_timeout)
    if not summarize(results):
        sys.exit(1)            # non-zero exit -> the sbatch job is marked FAILED


if __name__ == "__main__":
    main()
