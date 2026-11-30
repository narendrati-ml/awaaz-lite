"""LJSpeech clips -> 24 kHz FLAC + tiny-voca JSONL manifests.

Usage: LJ_WAVS=<dir> python build_lj.py <work>/data
LJ_WAVS holds either the LJSpeech-1.1 wavs (<id>.wav) or WaveFake's real clips (<id>_R.flac; what the
released model used). The transcripts are read from <work>/data/lj/LJSpeech-1.1/metadata.csv.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import soundfile as sf, soxr

SRC = Path(os.environ["LJ_WAVS"])
ROOT = Path(sys.argv[1])
META = ROOT / "lj/LJSpeech-1.1/metadata.csv"
OUT = ROOT / "lj/wav24"

def split_of(i):
    return "validation" if i % 100 == 0 else "test" if i % 100 == 50 else "train"

def convert(clip):
    target = OUT / f"{clip}.flac"
    if not target.exists():
        source = SRC / f"{clip}.wav"
        wave, sr = sf.read(source if source.exists() else SRC / f"{clip}_R.flac", dtype="float32")
        assert sr == 22050, sr
        wave = soxr.resample(wave, sr, 24000, quality="VHQ")
        peak = abs(wave).max()
        if peak > 0.99:
            wave *= 0.99 / peak
        sf.write(target.with_suffix(".tmp.flac"), wave, 24000, subtype="PCM_16")
        target.with_suffix(".tmp.flac").rename(target)
    return clip

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [line.rstrip("\n").split("|") for line in META.open(encoding="utf-8")]
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(convert, [r[0] for r in rows], chunksize=64))
    streams = {s: (ROOT / f"lj/{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "validation", "test")}
    for i, (clip, _, normalized) in enumerate(sorted(rows)):
        split = split_of(i)
        streams[split].write(json.dumps({"id": clip, "text": normalized.strip(), "voice_id": "LJ", "split": split,
                                         "audio": f"wav24/{clip}.flac", "origin": "LJSpeech-1.1",
                                         "source_license": "public domain"}, ensure_ascii=False) + "\n")
    for s, f in streams.items():
        f.close()
        print(s, sum(1 for _ in (ROOT / f"lj/{s}.jsonl").open()))
