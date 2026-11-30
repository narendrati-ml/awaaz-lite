"""Naturalness (UTMOS22 predicted MOS) and robustness checks for a tiny-voca checkpoint.

  python quality_eval.py synth  --checkpoint X.pt --ids data/lj/test.jsonl --output eval/q/final
  python quality_eval.py utmos  --dirs eval/q/final eval/q/step5000 eval/q/real --output eval/q/utmos.json
  python quality_eval.py robust --checkpoint X.pt --output eval/q/robust

`utmos` needs the SpeechMOS source in third_party/ (relative to this script's parent directory):
  git clone --depth 1 --branch v1.2.0 https://github.com/tarepan/SpeechMOS third_party/SpeechMOS
"""
import argparse, json, statistics, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

ROBUST = [
    # (category, text)
    ("long", "Thank you for calling. Your application has been received and is now under review by our team. "
             "You will receive a message on your registered mobile number within two working days. If any document "
             "is missing, we will contact you by email. Please keep your reference number handy for future "
             "conversations. Is there anything else I can help you with today?"),
    ("long", "The committee met on Tuesday to discuss the budget. After a long debate, the members agreed to "
             "postpone the decision until the next quarter, when the revised figures would be available. Several "
             "members expressed concern about the delay, but the chair insisted that a rushed decision would be worse."),
    ("numbers", "Your balance is 1,250.50 rupees."),
    ("numbers", "Call me at 9876543210."),
    ("numbers", "The meeting is on 12/03/2025 at 4:30 PM."),
    ("numbers", "We processed 3,456,789 transactions in 2024."),
    ("numbers", "The interest rate went up by 0.25% to 6.75%."),
    ("numbers", "Your OTP is 4 8 2 9 1 6."),
    ("numbers", "Room 404, 3rd floor, Block B."),
    ("currency", "The fee is $49.99 per month, or ₹3,999 per year."),
    ("abbrev", "Dr. Smith will see you at 10 a.m. on Mon."),
    ("abbrev", "Please complete your KYC and upload your PAN and Aadhaar."),
    ("abbrev", "The CEO of NASA met the FBI and the UN."),
    ("abbrev", "Mr. and Mrs. Johnson live on St. James St."),
    ("abbrev", "e.g., the API returns JSON, not XML."),
    ("names", "Priya Sharma and Rahul Verma are joining the call."),
    ("names", "Please contact Venkataraman Subramanian in Thiruvananthapuram."),
    ("names", "My name is Siobhan O'Sullivan, and I live in Worcestershire."),
    ("names", "Xiaoming Zhang flew from Guangzhou to Reykjavik."),
    ("web", "Email support@example.com or visit www.example.com/help."),
    ("web", "Download it from https://github.com/narendrati-ml/awaaz-lite."),
    ("caps", "THIS IS A VERY IMPORTANT NOTICE. PLEASE READ CAREFULLY."),
    ("punct", "Wait... what? Are you serious?! No -- absolutely not."),
    ("punct", "\"Hello,\" she said; \"it's (finally) done.\""),
    ("punct", "Yes. No. Maybe. Okay."),
    ("short", "Yes."),
    ("short", "Hi!"),
    ("short", "OK"),
    ("mixed", "iPhone 15 Pro vs. Galaxy S24: which is better?"),
    ("mixed", "Use COVID-19 guidelines, 2nd edition, section 4.2(b)."),
    ("question", "Have you received the documents that I sent yesterday evening?"),
    ("question", "Is this your correct address, or would you like to update it?"),
    ("hinglish", "Aap kaise ho? Main theek hoon."),
    ("repeat", "Buffalo buffalo Buffalo buffalo buffalo buffalo Buffalo buffalo."),
    ("tongue", "She sells seashells by the seashore, and the shells she sells are surely seashells."),
]


def synth(args):
    from tiny_voca import infer
    model = infer.load_model(args.checkpoint, "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    for line in args.ids.open(encoding="utf-8"):
        row = json.loads(line)
        wave, _ = infer.speak_text(model, row["text"], args.voice)
        sf.write(args.output / f"{row['id']}.wav", wave.numpy(), model.config.sample_rate, subtype="PCM_16")


def utmos(args):
    import sys, torchaudio
    # Reviewed local copy of tarepan/SpeechMOS v1.2.0 (UTMOS22 strong learner, MIT), not torch.hub's remote code.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party/SpeechMOS"))
    from speechmos.utmos22.strong.model import UTMOS22Strong
    predictor = UTMOS22Strong()
    predictor.load_state_dict(torch.hub.load_state_dict_from_url(
        "https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt",
        map_location="cpu", weights_only=True))
    predictor.eval()
    report = {}
    for d in args.dirs:
        scores = {}
        for path in sorted(Path(d).glob("*.*")):
            if path.suffix not in (".wav", ".flac"):
                continue
            wave, sr = sf.read(path, dtype="float32")
            x = torchaudio.functional.resample(torch.from_numpy(wave)[None], sr, 16000)
            with torch.no_grad():
                scores[path.stem] = float(predictor(x, 16000))
        values = list(scores.values())
        report[str(d)] = {"clips": len(values), "mean": statistics.mean(values), "stdev": statistics.stdev(values),
                          "median": statistics.median(values), "min": min(values), "max": max(values), "scores": scores}
        print(f"{d}: n={len(values)} mean={report[str(d)]['mean']:.3f} sd={report[str(d)]['stdev']:.3f}")
    args.output.write_text(json.dumps(report, indent=1))


def robust(args):
    from tiny_voca import infer
    from faster_whisper import WhisperModel
    model = infer.load_model(args.checkpoint, "cpu")
    asr = WhisperModel("small.en", device="cuda" if torch.cuda.is_available() else "cpu", compute_type="float16" if torch.cuda.is_available() else "int8")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (category, text) in enumerate(ROBUST, 1):
        start = time.perf_counter()
        try:
            wave, spoken = infer.speak_text(model, text, args.voice)
            wave = wave.numpy()
        except Exception as error:  # report, don't stop
            rows.append({"n": i, "category": category, "text": text, "error": f"{type(error).__name__}: {error}"})
            continue
        seconds = len(wave) / model.config.sample_rate
        path = args.output / f"{i:02d}-{category}.wav"
        sf.write(path, wave, model.config.sample_rate, subtype="PCM_16")
        import soxr
        audio16k = soxr.resample(wave, model.config.sample_rate, 16000).astype(np.float32)
        segments, _ = asr.transcribe(audio16k, beam_size=5, language="en")
        rows.append({"n": i, "category": category, "text": text, "transcript": " ".join(s.text.strip() for s in segments),
                     "seconds": round(seconds, 2), "chars_per_second": round(len(text) / max(seconds, 1e-3), 1),
                     "peak": round(float(np.abs(wave).max()), 3), "synth_ms": round((time.perf_counter() - start) * 1000),
                     "spoken": [str(s) for s in spoken] if isinstance(spoken, (list, tuple)) else str(spoken)})
        print(json.dumps(rows[-1], ensure_ascii=False)[:400])
    (args.output / "robust.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = parser.add_subparsers(dest="command", required=True)
p = sub.add_parser("synth"); p.add_argument("--checkpoint", type=Path, required=True); p.add_argument("--ids", type=Path, required=True)
p.add_argument("--voice", default="LJ"); p.add_argument("--output", type=Path, required=True)
p = sub.add_parser("utmos"); p.add_argument("--dirs", nargs="+", required=True); p.add_argument("--output", type=Path, required=True)
p = sub.add_parser("robust"); p.add_argument("--checkpoint", type=Path, required=True); p.add_argument("--voice", default="LJ")
p.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
{"synth": synth, "utmos": utmos, "robust": robust}[args.command](args)
