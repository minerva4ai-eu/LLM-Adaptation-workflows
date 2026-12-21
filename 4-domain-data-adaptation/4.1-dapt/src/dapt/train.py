"""Training entry: Lightning Trainer + a strategy chosen by `trainer.strategy` (single | ddp | fsdp | deepspeed)."""
import os
from pathlib import Path

# expandable_segments is deliberately OFF: on this ROCm stack it hid ~20 GiB outside PyTorch's allocator and was slower.
os.environ.pop("PYTORCH_HIP_ALLOC_CONF", None)
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def mem(tag: str) -> None:
    """Host-RAM debug. Enable with DAPT_MEM_DEBUG=1. Prints from local rank 0 of each node only:
    its own RSS, the sum of RSS over all processes on the node, and node-wide used/total RAM."""
    if os.environ.get("DAPT_MEM_DEBUG", "0") != "1":
        return
    if int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", "0"))) != 0:
        return
    try:
        import psutil
        me = psutil.Process()
        gib = 2 ** 30
        procs = [me] + me.parent().children(recursive=True) if me.parent() else [me]   # siblings under srun are not always visible
        vm = psutil.virtual_memory()
        print(f"[mem] {tag}: this proc {me.memory_info().rss / gib:.1f} GiB | "
              f"node used {(vm.total - vm.available) / gib:.1f} / {vm.total / gib:.1f} GiB "
              f"(host={os.uname().nodename})", flush=True)
    except Exception as e:                                  # debug must never kill the job
        print(f"[mem] {tag}: unavailable ({e})", flush=True)

def _cgroup_gib(name):
    for base in ("/sys/fs/cgroup", "/sys/fs/cgroup/memory"):
        for f in (name, "memory." + name if "." not in name else name):
            try:
                v = open(f"{base}/{f}").read().strip()
                return v if v == "max" else f"{int(v) / 2**30:.1f}"
            except Exception:
                pass
    return "n/a"


def start_mem_sampler(period: float = 3.0):
    """Prints node-wide used RAM + cgroup usage/limit every few seconds from local rank 0. DAPT_MEM_DEBUG=1."""
    if os.environ.get("DAPT_MEM_DEBUG", "0") != "1":
        return
    if int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", "0"))) != 0:
        return
    import threading, time, psutil

    def loop():
        while True:
            vm = psutil.virtual_memory()
            print(f"[mem-sampler] node used {(vm.total - vm.available) / 2**30:.1f} GiB | "
                  f"cgroup current={_cgroup_gib('memory.current')} peak={_cgroup_gib('memory.peak')} "
                  f"max={_cgroup_gib('memory.max')} GiB", flush=True)
            time.sleep(period)

    threading.Thread(target=loop, daemon=True).start()

def resolve_resume(cfg, out: Path):
    r = cfg.train.resume_from
    if r in (None, "", "null"):
        return None
    if r != "auto":
        return str(r)
    ckpt_dir = out / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("step-*"), key=lambda p: p.stat().st_mtime) if ckpt_dir.exists() else []
    return str(ckpts[-1]) if ckpts else None


def train(cfg) -> str:
    import lightning.pytorch as pl
    from .lit import DaptModule, PackedDataModule, build_trainer
    from .strategy import build_strategy, plan_steps, plan_trainer

    t = cfg.train
    mem("start")
    pl.seed_everything(int(t.seed), workers=True)
    out = Path(t.output_dir)
    plan = plan_trainer(cfg)
    for note in plan["notes"]:
        print(f"[dapt][warning] {note}")
    dm = PackedDataModule(cfg)
    mem("after datamodule")                                 # large jump here => PackedDataset loads the array into RAM (use mmap_mode="r")
    per_epoch, total = plan_steps(len(dm.train_ds), int(t.micro_batch_size), int(t.grad_accum_steps),
                                  plan["world_size"], float(t.epochs), int(t.max_steps))
    print(f"[dapt] {plan['strategy']} on world_size={plan['world_size']} ({plan['num_nodes']} node(s)); "
          f"{len(dm.train_ds)} blocks -> {per_epoch} steps/epoch, {total} total; val sets: {list(dm.val)}")
    strategy = build_strategy(plan, cfg)
    sharded_ac = plan["strategy"] == "fsdp" and cfg.trainer.fsdp.activation_checkpointing
    module = DaptModule(cfg, total, list(dm.val), bool(cfg.model.gradient_checkpointing) and not sharded_ac, plan)
    trainer = build_trainer(cfg, plan, strategy, total, bool(dm.val), out)
    mem("before fit")
    trainer.fit(module, datamodule=dm, ckpt_path=resolve_resume(cfg, out))
    mem("after fit")

    final_ckpt = out / "checkpoints" / "final.ckpt"
    if t.save_final_checkpoint:
        trainer.save_checkpoint(str(final_ckpt))          # collective (all ranks); a directory when sharded
        mem("after final checkpoint")
    from .export import export_hf
    export_hf(trainer, module, cfg, out / "final", final_ckpt)
    mem("after export")
    return str(out / "final")