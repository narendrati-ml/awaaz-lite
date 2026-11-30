# awaaz-lite

A 4.5M-parameter English text-to-speech model (18 MB) with a natural female voice. It is
[tiny-voca](https://github.com/n4ze3m/tiny-voca) fine-tuned on the real recordings of
[LJSpeech](https://keithito.com/LJ-Speech-Dataset/), and it runs on a CPU at 25 to 60 times real time.

tiny-voca ships two voices, F2 and M2, that were trained only on synthetic speech. awaaz-lite adds a
third voice, **LJ**, learned from 24 hours of a real human reader. On held-out sentences, Whisper
transcribes it as accurately as it transcribes the real recordings.

Listen: [`samples/final/`](samples/final/) (LJ, F2 and M2 reading the same four sentences).

| | |
|---|---|
| Parameters | 4,537,675 (tiny-voca + 384 for the new voice) |
| File | [`weights/tiny-voca-lj.pt`](weights/tiny-voca-lj.pt), 18 MB |
| Voices | **LJ** (new, American English, female), F2, M2 |
| Audio | 24 kHz mono |
| Speed | 26–41× real time on one CPU thread, 30–64× on four |
| Intelligibility | 2.6% word error rate (real recordings: 2.9%) |
| Naturalness | 4.26 predicted MOS (real recordings: 4.38) |
| License | Apache-2.0 |

## Quick start

The model runs with the upstream tiny-voca code at the commit it was trained with.

```bash
git clone https://github.com/narendrati-ml/awaaz-lite.git
cd awaaz-lite
python -m venv .venv && . .venv/bin/activate
pip install huggingface_hub "tiny-voca[own] @ git+https://github.com/n4ze3m/tiny-voca@4bf796d29ea775edd5a7cc5ee3a6806b3c3b91f6"
hf download n4ze3m/tiny-voca --include "phonemizer/*" --local-dir tiny-voca-assets
export TINY_VOCA_FRONTEND=own DIZIONE_DATA=tiny-voca-assets/phonemizer

python scripts/say.py --checkpoint weights/tiny-voca-lj.pt --text "Hello! How can I help you today?" --output hello.wav
```

`--voices F2` or `--voices M2` select the original voices, and `--speed` changes the speaking
rate. Long text is read one sentence at a time. In Python:

```python
from tiny_voca import infer
model = infer.load_model("weights/tiny-voca-lj.pt", "cpu")
wave, spoken = infer.speak_text(model, "Your verification is complete.", "LJ")   # float tensor, 24 kHz
```

The upstream command-line tool (`python -m tiny_voca.infer`) only accepts `--voice F2|M2`, so use
`scripts/say.py` or the Python API for LJ.

## Results

### Intelligibility and prosody

Evaluated with tiny-voca's `evaluate` module: Whisper `small.en` transcribes the generated speech,
which is compared with the recordings of the same sentences. Test sentences are 40 held-out LJSpeech
clips that were never trained on, and new sentences are tiny-voca's 8 built-in sentences that are not
in LJSpeech. Full reports: [`results/eval/`](results/eval/).

| | Step 5,000 | **Step 30,000 (released)** | Real recordings |
|---|---:|---:|---:|
| Word error rate, test sentences | 14.6% | **2.6%** | 2.9% |
| Word error rate, new sentences (LJ, F2, M2) | 0% | **0%** | — |
| Pitch variation (std. dev.) | 3.72 st | **3.88 st** | 4.04 st |
| Length relative to the recording | 0.97 | 0.97 | 1.00 |

The word error rate measures whether the words come out right, not how human the voice sounds;
the next two sections cover that. The test sets are small, so treat these figures as a sanity check
rather than a benchmark.

### Naturalness (predicted MOS)

[UTMOS22](https://github.com/sarulab-speech/UTMOS22) (strong learner) predicts the mean opinion score
that human listeners would give, from 1 to 5. Scored on all 131 test sentences; per-clip scores are
in [`results/quality/utmos.json`](results/quality/utmos.json).

| | Mean | Std. dev. | Clips below 4.0 |
|---|---:|---:|---:|
| Real LJSpeech recordings | 4.38 | 0.09 | 0 |
| **awaaz-lite, step 30,000 (released)** | **4.26** | 0.21 | 20 |
| awaaz-lite, step 5,000 | 4.30 | 0.17 | 11 |

The released model is 0.12 below the real speaker on average, and scores as high as the recording
or higher on 47 of the 131 sentences. Training past step 5,000 made the words much more accurate
(14.6% → 2.6% word error rate) but did not raise predicted naturalness; the two checkpoints are
statistically tied, with a few more low outliers at step 30,000. A predicted MOS is not a listening
test; no human ratings have been collected.

### Detectability

Each clip was scored by two anti-spoofing detectors (AASIST models from a separate project) at
their own decision thresholds. Scores are in [`results/quality/`](results/quality/).

| Detector | Real recordings flagged as fake | awaaz-lite clips flagged as fake |
|---|---:|---:|
| SSL-AASIST, trained on ASVspoof 2019 + ASVspoof 5 + FoR + WaveFake | 0 / 131 | **131 / 131** |
| AASIST, trained on ASVspoof 2019 only | 111 / 131 | 131 / 131 |

The SSL-AASIST model separates the two sets completely (mean score +14.1 for real, −8.8 for
generated; threshold 10.5). Its training data includes WaveFake, which contains this same speaker,
both the real LJSpeech clips and vocoded copies of them, so it is a demanding test. The
ASVspoof-2019-only model also flags most real LJSpeech clips, so its result says nothing about this
voice. In short: the voice sounds close to the original by predicted MOS, but a current detector
identifies it as synthetic every time.

### Robustness on difficult text

35 hand-written inputs (long paragraphs, numbers, currency, dates, abbreviations, names, URLs,
capitals, heavy punctuation, very short inputs), each synthesized and transcribed with Whisper.
Inputs, transcripts and timings: [`results/quality/robustness.json`](results/quality/robustness.json).

- **No failures of the audio itself.** No crashes, no runaway or truncated audio, no clipping
  (peak 0.66). Two paragraphs of 19 and 23 seconds were transcribed word for word.
- **Handled correctly:** amounts (`1,250.50 rupees`, `$49.99`, `₹3,999`), large numbers,
  percentages, phone numbers and OTPs read digit by digit, ordinals, `Dr.`, `Mr.`/`Mrs.`, `St.`,
  `e.g.`, `vs.`, acronyms (`KYC`, `NASA`, `FBI`), all-caps text, emails and URLs, and common Indian
  names (Priya Sharma, Venkataraman Subramanian, Thiruvananthapuram).
- **Problems found:**
  - `12/03/2025` is read as *December 3rd*, US style. Expand dates before synthesis if they are
    day-first.
  - `Aadhaar` came out as *"odd harp"*. Words missing from the English dictionary are guessed from
    their spelling, so Indian terms need a pronunciation entry or respelling.
  - Unfamiliar non-English names were garbled (*Siobhan*, *Xiaoming Zhang*).
  - Romanized Hindi (`Aap kaise ho? Main theek hoon.`) is read as English and is not
    understandable. The model is English-only.

### Speed on a CPU

Median of five runs, PyTorch 2.7.1, on a shared 8-vCPU Intel Xeon @ 2.20 GHz cloud VM that had
other jobs running (load average about 3). An idle machine will be somewhat faster.

| Sentence | Audio | 1 thread | 4 threads |
|---|---:|---:|---:|
| Short ("Hello! How can I help you today?") | 2.2 s | 82 ms (26×) | 71 ms (30×) |
| Medium (one 11-word sentence) | 4.9 s | 119 ms (41×) | 76 ms (64×) |
| Long (three sentences) | 12.6 s | 339 ms (37×) | 246 ms (51×) |

Loading the model takes 0.2–0.4 s, and the process peaks at about 530 MB of RAM, most of it PyTorch.
tiny-voca's ONNX exporter (`python -m tiny_voca.export`) works for smaller deployments but has not
been tested with this checkpoint.

## Dataset

[LJSpeech 1.1](https://keithito.com/LJ-Speech-Dataset/), public domain: 13,100 clips (about 24
hours) of one female speaker reading non-fiction books, recorded for LibriVox.

- **Audio.** The original 22.05 kHz clips were resampled to 24 kHz with soxr (very high quality)
  and saved as 16-bit FLAC. For this run they were taken from the bona fide part of the WaveFake
  dataset, which contains the unmodified LJSpeech files; the official archive gives the same audio.
- **Text.** The normalized transcription column of LJSpeech's `metadata.csv`, with numbers and
  abbreviations already spelled out.
- **Splits.** Clips sorted by ID: every 100th clip is validation, every 100th clip offset by 50 is
  test, and the rest is training. No sentence text is shared between splits. The lists are in
  [`data/splits/`](data/splits/).

| Split | Clips |
|---|---:|
| Train | 12,804 (12,838 minus 34 rejected) |
| Validation | 131 |
| Test | 131 |

Forced alignment rejected 34 training clips, most often because vowels were not detected as voiced
(25 clips) or a phone was implausibly long (6 clips). They are listed with reasons in
[`data/splits/train-rejected-by-alignment.tsv`](data/splits/train-rejected-by-alignment.tsv).

## How it was trained

The pipeline is tiny-voca's own: acoustic features with librosa's pyin pitch tracker, phoneme
durations from forced alignment with `facebook/wav2vec2-lv-60-espeak-cv-ft`, and the dizione
phonemizer. What is new here:

1. **Starting point.** The released `tiny-voca.pt` holds inference weights only, so
   [`scripts/make_init.py`](scripts/make_init.py) wraps it as a step-0 training checkpoint and grows
   the voice table from (F2, M2) to (F2, M2, LJ). LJ starts as a copy of F2.
2. **Fine-tuning,** 30,000 steps on LJ only:

   | | Steps 0–2,000 | Steps 2,000–30,000 |
   |---|---|---|
   | Losses | Spectral only | Spectral + adversarial (discriminators trained from scratch) |
   | Batch | 9,000 frames, up to 32 clips | 4,500 frames, up to 16 clips |
   | Learning rate | 2e-4, 500 warm-up steps | same schedule (100k-step half-life) |
   | Prosody conditioning | Recorded for 1,000 steps, then phased out over 3,000 | Predicted only |

   The batch was halved at step 2,000 because the adversarial phase did not fit in the GPU memory
   left over by other jobs. The complete recipe is in
   [`results/training/recipe.json`](results/training/recipe.json).
3. **Hardware.** One NVIDIA L4 (24 GB) shared with other workloads, at a median of 1.84 steps/s.
   The run peaked at about 2 GB of RAM and 4.6 GB of GPU memory. Training took about 5.5 hours of
   wall time; feature extraction (about 10 CPU-hours) and alignment (12 minutes) came before it.
4. **Progress.** Validation mel loss fell from 0.692 at step 1,000 to 0.647 at step 30,000, with
   most of the gain in the first 10,000 steps. Per-step metrics are in
   [`results/training/`](results/training/), and samples from step 5,000 are in
   [`samples/step-05000/`](samples/step-05000/) for comparison.

[`docs/TRAINING_LOG.md`](docs/TRAINING_LOG.md) records the problems hit along the way and their fixes.

### Reproducing the training

```bash
# Work directory with the tiny-voca checkout, the venv, data and outputs
mkdir work && cd work
git clone https://github.com/n4ze3m/tiny-voca code && git -C code checkout 4bf796d
git -C code apply ../awaaz-lite/patches/train-no-preload-cache.patch
python -m venv venv && venv/bin/pip install -e "code[own,prepare,annotate,evaluate]"
export HF_HOME=$PWD/.hf      # pipeline.sh reads the aligner from here, offline
venv/bin/hf download n4ze3m/tiny-voca tiny-voca.pt "phonemizer/*" --local-dir weights
venv/bin/hf download facebook/wav2vec2-lv-60-espeak-cv-ft
# LJSpeech: metadata.csv into data/lj/LJSpeech-1.1/, and the wavs anywhere
LJ_WAVS=/path/to/LJSpeech-1.1/wavs ../awaaz-lite/scripts/pipeline.sh
```

[`patches/train-no-preload-cache.patch`](patches/train-no-preload-cache.patch) is a one-line change
to tiny-voca's trainer. With `--no-preload`, it also turns off the in-memory feature cache, so RAM
stays flat instead of growing to the full 11 GB feature set.

## Limitations

- **American English only,** from one speaker. Foreign names and unusual spellings are often
  mispronounced, as in tiny-voca.
- **Bandwidth.** LJSpeech was recorded at 22.05 kHz, so the voice has no content above about
  11 kHz, and the recordings' slight room echo is part of the voice.
- **Prosody** is predicted deterministically. Questions and emotional lines sound flatter than a
  person would say them.
- **F2 and M2** were not trained further, so their sound may have drifted from the originals. They
  still read the new sentences without errors.
- **Detectable.** A current anti-spoofing detector flags every generated clip (see
  [Detectability](#detectability)).
- **Naturalness is predicted, not rated.** No human listening test has been run.

## Repository layout

```
weights/      tiny-voca-lj.pt (inference checkpoint) and config.json
samples/      final/ and step-05000/ example clips
scripts/      say.py (inference), build_lj.py, make_init.py, merge_shards.py, pipeline.sh,
              quality_eval.py (UTMOS and robustness checks)
patches/      the one-line tiny-voca trainer change
data/splits/  train / validation / test clip IDs and rejected clips
results/      evaluation reports and training metrics
docs/         TRAINING_LOG.md
```

## Credits and license

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). awaaz-lite is a derived work of
[tiny-voca](https://github.com/n4ze3m/tiny-voca) by Muhammed Nazeem (Apache-2.0), including its
model weights and training code. The new voice is learned from
[LJSpeech](https://keithito.com/LJ-Speech-Dataset/) by Keith Ito and Linda Johnson (public domain).
Training also used the dizione phonemizer, `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0) for
alignment, and Whisper (MIT) and UTMOS22 (MIT, via [SpeechMOS](https://github.com/tarepan/SpeechMOS))
for evaluation; none of these are included in this repository.
