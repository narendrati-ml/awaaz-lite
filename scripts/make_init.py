"""Wrap the released inference export as a step-0 training checkpoint for `train --init-from --new-data`.

The voice tables grow from (F2, M2) to the speakers in --config; each new voice starts as a copy of
--seed-voice. Only model.* tensors are written, so the trainer reports the auxiliary mel head as new,
starts a fresh optimizer, and (step 0 <= gan_start) trains the discriminators from scratch.
"""
import argparse, json
from pathlib import Path
import torch
from tiny_voca.config import CHECKPOINT_FORMAT, Config
from tiny_voca.model import TinyVoca

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--export", type=Path, required=True)
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--seed-voice", default="F2")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

export = torch.load(args.export, map_location="cpu", weights_only=True)
assert export["format_version"] == CHECKPOINT_FORMAT
old, new = Config.from_dict(export["config"]), Config.from_dict(json.loads(args.config.read_text()))
model = TinyVoca(new)
weights = model.state_dict()
for name, tensor in export["model"].items():
    if name in ("voices.weight", "frame_voices.weight"):
        grown = weights[name].clone()
        for voice in new.speakers:
            source = voice if voice in old.speakers else args.seed_voice
            grown[new.speakers.index(voice)] = tensor[old.speakers.index(source)]
        weights[name] = grown
    else:
        assert weights[name].shape == tensor.shape, name
        weights[name] = tensor
model.load_state_dict(weights)  # strict: every tensor accounted for
torch.save({"format_version": CHECKPOINT_FORMAT, "config": new.to_dict(), "frontend": export["frontend"]["fingerprint"],
            "annotation": export["annotation"], "step": 0, "datasets": [],
            "recipe": {"gan_start": 0, "released_step": export["step"], "seed_voice": args.seed_voice},
            "system": {"model." + k: v for k, v in weights.items()}}, args.output)
print(f"wrote {args.output}: voices {new.speakers}, new voices seeded from {args.seed_voice}")
