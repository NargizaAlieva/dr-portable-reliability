import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from drrel.models import build_model

def main():
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("target")
    a = p.parse_args()
    model = build_model("retfound", retfound_weights=a.source, full_finetune=True)
    state = {k: v for k, v in model.state_dict().items() if not k.startswith(("head.", "fc_norm."))}
    torch.save({"model": state}, a.target)
    print(f"Saved {len(state)} tensors to {a.target} ({Path(a.target).stat().st_size / 1e9:.2f} GB)")

if __name__ == "__main__":
    main()
