"""Export a Lightning checkpoint to a Hugging Face model dir. Needed only if the in-process export at the end of
training failed, or to export a rolling/milestone checkpoint.
    python scripts/export_hf.py experiment=... ckpt_path=outputs/legal_dapt/checkpoints/final.ckpt export_dir=outputs/legal_dapt/final
FSDP sharded directory: first run  python -m lightning.pytorch.utilities.consolidate_checkpoint <dir>  and pass <dir>.consolidated
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works even if `dapt` is not installed

import hydra


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg):
    from dapt.export import export_from_checkpoint
    if not cfg.ckpt_path or not cfg.export_dir:
        sys.exit("set ckpt_path=... and export_dir=...")
    print("written:", export_from_checkpoint(cfg, cfg.ckpt_path, cfg.export_dir))


if __name__ == "__main__":
    main()
