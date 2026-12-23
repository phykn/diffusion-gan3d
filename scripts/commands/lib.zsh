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

# check_lr NAME LR_RUN
check_lr() {
  local name=$1 run=$2
  step "Check LR generation" $PY scripts/check/02_generate.py --run "$run"
  if [[ $name == anode ]]; then
    step "Check LR generation (deeper half)" $PY scripts/check/02_generate.py \
      --run "$run" --depth-origin 128
  fi
  step "Check anchors" $PY scripts/check/03_anchor.py --run "$run"
  # A simulated sample has real 3D volumes to compare tilts with.
  local -a real
  real=(data/simul/$name/volumes/*.tiff(N))
  if (( $#real )); then
    step "Check particle tilt vs real" $PY scripts/check/05_tilt.py \
      --run "$run" --real "${real[@]}"
  fi
}

# check_truth NAME SR_RUN: a simulated sample has real 3D volumes to compare SR with.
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
      --run "$run" --depth-origin $origin --real "${real[@]}"
  done
}

# is_running BASE: a train.py still writes run/BASE-lr or run/BASE-sr.
is_running() {
  pgrep -f -- "train\\.py .*--run-dir $1( |\$)" >/dev/null
}

# find_unfinished NAME: set LAST to the newest stage folder of the sample when it can
# be continued: a stopped stage with a checkpoint, or a finished LR without its SR.
find_unfinished() {
  LAST=
  local -a newest steps
  # By train.yaml, written once at the start: a folder's own date changes later.
  newest=(run/<->-<->-$1(|-r<->)-(lr|sr)/train.yaml(N.om[1]:h))
  (( $#newest )) || return 1
  local last=$newest[1]
  is_running "${last%-*}" && finish 1 "Already training: $last"
  if [[ -f $last/.done ]]; then
    [[ $last == *-lr && ! -e ${last%-lr}-sr ]] || return 1
  else
    steps=($last/checkpoints/step_*.complete(N))
    (( $#steps )) || finish 1 \
      "$last has no checkpoint yet. If its training is not running, delete that folder."
  fi
  LAST=$last
}

# next_run BASE: BASE-r2, BASE-r3, ..., the first name no stage uses.
next_run() {
  local base=${1%-r<2->} count=2
  while [[ -e $base-r$count-lr || -e $base-r$count-sr ]]; do (( ++count )); done
  print -r -- "$base-r$count"
}

# launch_training NAME: continue the sample's stopped run if asked to; otherwise
# generate missing simulated data and train LR then SR. Then run the checks.
launch_training() {
  local name=$1 run lr answer=n
  if find_unfinished "$name"; then
    echo "${B}Unfinished run: $LAST${N}"
    read "answer?Continue it instead of starting a new one? [y/N] "
  fi
  if [[ $answer == [yY]* ]]; then
    run=${LAST%-*}
    lr=$run-lr
    if [[ ! -f $LAST/.done ]]; then
      run=$(next_run "$run")
      step "Continue $LAST" caffeinate -i $PY train.py --resume "$LAST" --run-dir "$run"
      # A continued SR keeps the LR run it started from.
      lr=$run-lr
      [[ $LAST == *-sr ]] && lr=$(sed -n 's/^ *lr_run: //p' "$LAST/train.yaml")
    fi
  else
    run=$(new_run "$name")
    lr=$run-lr
    if [[ -f scripts/simul/$name.yaml && ! -d data/simul/$name/volumes ]]; then
      step "Generate simulated $name data" $PY scripts/simul/run.py \
        --config "scripts/simul/$name.yaml"
    fi
    step "Check training crops" $PY scripts/check/01_dataset.py --sample "$name"
  fi
  if [[ ! -f $run-sr/.done ]]; then
    step "Train $run-lr, then $run-sr" caffeinate -i $PY train.py "$name" \
      --run-dir "$run" ${STEPS:+--steps=$STEPS} ${SR_STEPS:+--sr-steps=$SR_STEPS}
  fi
  check_lr "$name" "$lr"
  step "Check SR generation" $PY scripts/check/04_hr.py --run "$run-sr"
  check_truth "$name" "$run-sr"
  finish 0 Done "LR model" "$lr" "SR model" "$run-sr" Checks checks/
}
