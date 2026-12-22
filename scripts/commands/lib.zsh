# Shared by the .command files: source after cd to the project root.

PY=.venv/bin/python

# Colors only in a terminal; NO_COLOR turns them off.
if [[ -t 1 && -z $NO_COLOR ]]; then
  B=$'\e[1m' D=$'\e[2m' R=$'\e[31m' G=$'\e[32m' C=$'\e[36m' N=$'\e[0m'
fi
STEP=0

# finish CODE HEADLINE [LABEL VALUE]...: a green or red summary, then wait.
finish() {
  local code=$1 color=$G mark="✓"
  (( code )) && color=$R mark="✗"
  echo
  echo "${B}${color}${mark} $2${N}"
  shift 2
  while (( $# >= 2 )); do
    printf "  ${D}%-12s${N}%s\n" "$1" "$2"
    shift 2
  done
  echo
  read "?${D}Press Enter to close.${N}"
  exit "$code"
}

step() {
  local title=$1
  (( ++STEP ))
  echo
  echo "${B}${C}━━ Step $STEP · $title${N}"
  shift
  "$@" || finish 1 "Failed at step $STEP: $title" Command "$*"
}

new_run() {
  print -r -- "run/$(date +%Y%m%d-%H%M)-$1"
}

[[ -x $PY ]] || finish 1 "Missing $PY. Create the project .venv first."

check_lr() {
  local name=$1 run=$2
  step "Check LR generation" $PY scripts/check/02_generate.py --run "$run-lr"
  if [[ $name == anode ]]; then
    step "Check LR generation (deeper half)" $PY scripts/check/02_generate.py \
      --run "$run-lr" --depth-origin 128
  fi
  step "Check anchors" $PY scripts/check/03_anchor.py --run "$run-lr"
  # A simulated sample has real 3D volumes to compare tilts with.
  local -a real
  real=(data/simul/$name/volumes/*.tiff(N))
  if (( $#real )); then
    step "Check particle tilt vs real" $PY scripts/check/05_tilt.py \
      --run "$run-lr" --real "${real[@]}"
  fi
}

# check_truth NAME RUN: a simulated sample has real 3D volumes to compare SR with.
check_truth() {
  local name=$1 run=$2 origin
  local -a real origins
  real=(data/simul/$name/volumes/*.tiff(N))
  (( $#real )) || return 0
  origins=(0)
  # Both halves of the depth-graded coating.
  [[ $name == anode ]] && origins=(0 128)
  for origin in $origins; do
    step "Compare with real 3D (depth $origin)" $PY scripts/check/06_truth.py \
      --run "$run-sr" --depth-origin $origin --real "${real[@]}"
  done
}

# launch_training NAME: generate missing simulated data, train LR then SR, run the checks.
launch_training() {
  local name=$1 run
  run=$(new_run "$name")
  if [[ -f scripts/simul/$name.yaml && ! -d data/simul/$name/volumes ]]; then
    step "Generate simulated $name data" $PY scripts/simul/run.py \
      --config "scripts/simul/$name.yaml"
  fi
  step "Check training crops" $PY scripts/check/01_dataset.py --sample "$name"
  step "Train $run-lr, then $run-sr" caffeinate -i $PY train.py "$name" \
    --run-dir "$run" ${STEPS:+--steps=$STEPS} ${SR_STEPS:+--sr-steps=$SR_STEPS}
  check_lr "$name" "$run"
  step "Check SR generation" $PY scripts/check/04_hr.py --run "$run-sr"
  check_truth "$name" "$run"
  finish 0 Done "LR model" "$run-lr" "SR model" "$run-sr" Checks checks/
}
