#!/usr/bin/env bash
# Reproduce the run: LJSpeech -> features -> alignment -> fine-tune -> samples.
# Run from a work directory laid out as described in README.md ("Reproducing the training").
# Peak use measured during the real run: about 2 GB RAM and 4.6 GB GPU memory.
set -euo pipefail
W=${W:-$(pwd)}
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd $W
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TINY_VOCA_FRONTEND=own DIZIONE_DATA=$W/weights/phonemizer HF_HOME=$W/.hf
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
PY=$W/venv/bin/python
SHARDS=${SHARDS:-6}
STEPS=30000

log() { echo "[$(date '+%F %T')] $*"; }

# 1. 24 kHz audio + manifests (see build_lj.py for where the LJSpeech clips are read from).
[ -f data/lj/train.jsonl ] || $PY $REPO/scripts/build_lj.py $W/data

# 2. Acoustic features (librosa pyin is slow: about 3 s of CPU per clip). Shards run in parallel;
#    they start a minute apart so their numba compile caches do not collide.
[ -f config.json ] || $PY -c "
import json; from tiny_voca.config import Config
d = Config().to_dict(); d['speakers'] = ['F2', 'M2', 'LJ']; open('config.json', 'w').write(json.dumps(d, indent=2) + '\n')"
for split in validation test; do
  grep -qs '"complete": true' features/$split.preparation.json ||
    $PY -m tiny_voca.prepare --inputs data/lj/$split.jsonl --split $split --output features --config config.json --resume
done
if [ ! -f features/train.jsonl ]; then
  (cd data/lj && split -n l/$SHARDS -d --additional-suffix=.jsonl train.jsonl train-shard-)
  for i in $(seq 0 $((SHARDS - 1))); do
    nice -n 10 $PY -m tiny_voca.prepare --inputs data/lj/train-shard-0$i.jsonl --split train \
      --output features-shard$i --config config.json --resume &
    sleep 60
  done
  wait
  $PY $REPO/scripts/merge_shards.py $W
fi

# 3. Forced alignment (phoneme durations).
grep -qs '"complete": true' annotations/annotations.json ||
  $PY -m tiny_voca.annotate --features features --output annotations --dataset-revision lj-1.1 --config config.json \
    $([ -d annotations ] && echo --resume)

# 4. Fine-tune. Stage A (steps 0-2000, spectral losses only) used 9000-frame batches; stage B (2000-30000, with the
#    adversarial loss) used half that to fit beside other jobs on a shared 24 GB GPU. --no-preload together with
#    patches/train-no-preload-cache.patch keeps RAM flat instead of caching all 11 GB of features.
COMMON=(--train annotations/train.jsonl --validation annotations/validation.jsonl --config config.json
        --learning-rate 2e-4 --warmup 500 --gan-start 2000 --gan-ramp 3000 --gan-ratio 0.7
        --teacher-hold 1000 --teacher-ramp 3000 --teacher-final 0 --save-every 1000 --keep-every 5000
        --max-seconds 3600 --no-preload)
step() { $PY -c "import torch; print(torch.load('$1', map_location='cpu', weights_only=True)['step'])"; }
train() {   # train RUN STEPS INIT [extra args]: start or resume a run until it reaches STEPS
  local run=$1 steps=$2 init=$3; shift 3
  for attempt in $(seq 1 40); do
    if [ -f $run/last.pt ]; then
      [ "$(step $run/last.pt)" -ge $steps ] && return
      $PY -m tiny_voca.train "${COMMON[@]}" --output $run --steps $steps "$@" --resume $run/last.pt || log "train exited with $?"
    else
      $PY -m tiny_voca.train "${COMMON[@]}" --output $run --steps $steps "$@" --init-from $init || log "train exited with $?"
    fi
  done
  return 1
}
[ -f weights/init-3voice.pt ] || $PY $REPO/scripts/make_init.py --export weights/tiny-voca.pt --config config.json --output weights/init-3voice.pt
[ -f runs/lj-ft/step-00002000.pt ] || train runs/lj-ft 2000 weights/init-3voice.pt --new-data
train runs/lj-ft2 $STEPS runs/lj-ft/step-00002000.pt --batch-frames 4500 --max-batch 16

# 5. Samples for every kept checkpoint.
for ckpt in runs/lj-ft2/step-*.pt; do
  [[ $ckpt == *-inference.pt ]] && continue
  n=$(basename $ckpt .pt)
  [ -d samples/$n ] && continue
  $PY -c "
import torch; from tiny_voca.train import export_model, TrainingSystem; from tiny_voca.config import Config
s = torch.load('$ckpt', map_location='cpu', weights_only=True); t = TrainingSystem(Config.from_dict(s['config']))
t.load_state_dict(s['system']); export_model(t.model, 'runs/lj-ft2/$n-inference.pt', s['step'], s['annotation'])"
  $PY $REPO/scripts/say.py --checkpoint runs/lj-ft2/$n-inference.pt --voices LJ F2 M2 --output samples/$n
done
log "pipeline done"
