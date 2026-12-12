import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drrel import config
from drrel.train import run

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(config.MODELS), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--subset", type=int, choices=[10, 25, 50, 100], default=100)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--retfound-weights", default=None)
    p.add_argument("--full-finetune", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--restart", action="store_true")
    p.add_argument("--task", choices=["dr", "quality"], default="dr")
    p.add_argument("--keep-weights", action="store_true")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--warmup-epochs", type=float, default=None)
    p.add_argument("--clip-grad", type=float, default=None)
    a = p.parse_args()
    for seed in a.seeds:
        run(a.model, seed, subset=a.subset, epochs=a.epochs, workers=a.workers,
            retfound_weights=a.retfound_weights, full_finetune=a.full_finetune,
            pretrained=not a.no_pretrained, limit=a.limit, device=a.device, restart=a.restart, task=a.task, keep_weights=a.keep_weights,
            lr=a.lr, warmup_epochs=a.warmup_epochs, clip_grad=a.clip_grad)

if __name__ == "__main__":
    main()
