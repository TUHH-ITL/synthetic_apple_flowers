# Helpers for gpuq job scripts (see /home/workstation/gpuq/gpuq.py).
#
# Every step skips itself when its output already exists, so a job cut off by
# a crash or reboot is simply run again by the queue and picks up where the
# finished outputs end. The worker sets CUDA_VISIBLE_DEVICES; configs use cuda:0.
set -o pipefail
cd /home/workstation/oskar/synthetic_apple_flowers
PY=.venv/bin/python

cfg_get() {  # yaml key path, e.g. cfg_get file.yaml paths.output_dir
  $PY -c "import yaml,sys; c=yaml.safe_load(open(sys.argv[1]))
for k in sys.argv[2].split('.'): c=c[k]
print(c)" "$1" "$2"
}

train_cfg() {  # Mask R-CNN train config -> <output_dir>/model_final.pth
  local out; out=$(cfg_get "$1" paths.output_dir)
  [ -f "$out/model_final.pth" ] && { echo "skip train $1"; return 0; }
  mkdir -p "$out"
  echo "$(date +%T) train $1"
  $PY -m experiments.training.maskrcnn.train --config "$1" > "$out.train.log" 2>&1
}

test_cfg() {  # Mask R-CNN test config -> <output_dir>/test_metrics.json
  local out; out=$(cfg_get "$1" paths.output_dir)
  [ -f "$out/test_metrics.json" ] && { echo "skip test $1"; return 0; }
  mkdir -p "$out"
  echo "$(date +%T) test $1"
  $PY -m experiments.training.maskrcnn.test --config "$1" > "$out.log" 2>&1
}

train_and_test() {  # train config, then any number of test configs
  local train=$1; shift
  train_cfg "$train" || return 1
  for t in "$@"; do test_cfg "$t" || return 1; done
}

render_dataset() {  # output dir, then generate_dataset.py arguments
  local out=$1; shift
  [ -f "$out/coco_annotations.json" ] && { echo "skip render $out"; return 0; }
  # A render cut off part-way leaves a partial dataset; start it clean.
  rm -rf "$out"
  mkdir -p "$(dirname "$out")"
  echo "$(date +%T) render $out"
  PYTHONUNBUFFERED=1 .venv/bin/blenderproc run scripts/generate_dataset.py -- --output "$out" "$@" > "$out.log" 2>&1 \
    && [ -f "$out/coco_annotations.json" ] || { echo "render $out failed"; return 1; }
  $PY scripts/analysis/find_redless_tiles.py "$out"
}

build_batch() {  # dataset dir, batch root, training tiles to match
  [ -d "$2/annotations" ] || $PY scripts/build_ab_batch.py --dataset "$1" --out "$2" || return 1
  $PY scripts/match_ab_batch_size.py --batch-root "$2" --target-tiles "$3"
}

m2f_train_and_test() {  # Mask2Former train config, then test configs
  local train=$1 out; shift
  out=$(cfg_get "$train" paths.output_dir)
  if [ ! -f "$out/model_final.pth" ]; then
    mkdir -p "$out"; echo "$(date +%T) m2f train $train"
    $PY -m experiments.training.mask2former.train --config "$train" > "$out.train.log" 2>&1 || return 1
  fi
  m2f_test "$@"
}

m2f_test() {  # Mask2Former test configs
  local t out
  for t in "$@"; do
    out=$(cfg_get "$t" paths.output_dir)
    [ -f "$out/test_metrics.json" ] && continue
    mkdir -p "$out"; echo "$(date +%T) m2f test $t"
    $PY -m experiments.training.mask2former.test --config "$t" > "$out.log" 2>&1 || return 1
  done
}
