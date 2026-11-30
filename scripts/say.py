"""Synthesize speech with any voice of a tiny-voca checkpoint (the upstream CLI only offers F2/M2).

  python scripts/say.py --checkpoint weights/tiny-voca-lj.pt --text "Hello there." --output hello.wav
  python scripts/say.py --checkpoint weights/tiny-voca-lj.pt --voices LJ F2 M2 --output samples/   # test sentences
"""
import argparse
from pathlib import Path
import soundfile as sf
from tiny_voca import infer

SENTENCES = [
    "Hello! Thanks for calling. How can I help you today?",
    "Your verification is complete, and the documents have been submitted successfully.",
    "On the twenty-third of March, nineteen ninety-eight, the committee met for the last time.",
    "Wait, are you sure that's the right address? I thought you moved last year.",
]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--voices", nargs="+", default=["LJ"])
parser.add_argument("--text", help="Text to read; the output is then a single .wav file")
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--output", type=Path, required=True, help="A .wav path with --text, else a directory")
args = parser.parse_args()
model = infer.load_model(args.checkpoint, "cpu")
if args.text:
    wave, _ = infer.speak_text(model, args.text, args.voices[0], speed=args.speed)
    sf.write(args.output, wave.numpy(), model.config.sample_rate, subtype="PCM_16")
    print(f"wrote {args.output}")
else:
    args.output.mkdir(parents=True, exist_ok=True)
    for voice in args.voices:
        for i, text in enumerate(SENTENCES, 1):
            wave, _ = infer.speak_text(model, text, voice, speed=args.speed)
            sf.write(args.output / f"{voice}-{i}.wav", wave.numpy(), model.config.sample_rate, subtype="PCM_16")
    print(f"wrote {len(args.voices) * len(SENTENCES)} clips to {args.output}")
