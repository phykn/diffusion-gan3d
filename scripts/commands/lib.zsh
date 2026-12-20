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
      --run "$run-lr" --real "${real[@]}" --real-stride 2
  fi
}

launch_training() {
  local name=$1 mode=$2 sample=$1 run lr
  local -a stage_flag extra_steps
  if [[ $mode == sr ]]; then
    local -a candidates
    candidates=(run/*-${name}-lr(N/On[1]))
    lr=${candidates[1]}
    [[ -n $lr ]] || finish 1 "No run/*-${name}-lr. Run train_${name}_1st.command first."
    [[ -f $lr/.done ]] || finish 1 "$lr is still training or was interrupted."
    run=${lr%-lr}
    [[ ! -f $run-sr/.done ]] || finish 1 "$run-sr is already trained. Run train_${name}_1st.command for a new run."
    step "Train $run-sr from $run-lr" caffeinate -i $PY train.py "$sample" \
      --run-dir "$run" ${SR_STEPS:+--sr-steps=$SR_STEPS}
  else
    run=$(new_run "$name")
    if [[ -f scripts/simul/$name.yaml && ! -d data/simul/$name/volumes ]]; then
      step "Generate simulated $name data" $PY scripts/simul/run.py \
        --config "scripts/simul/$name.yaml"
    fi
    step "Check training crops" $PY scripts/check/01_dataset.py --sample "$sample"
    local title="Train $run-lr"
    if [[ $mode == lr ]]; then
      stage_flag=(--lr-only)
    else
      title+=", then $run-sr"
      extra_steps=(${SR_STEPS:+--sr-steps=$SR_STEPS})
    fi
    step "$title" caffeinate -i $PY train.py "$sample" "${stage_flag[@]}" \
      --run-dir "$run" ${STEPS:+--steps=$STEPS} "${extra_steps[@]}"
    check_lr "$name" "$run"
    if [[ $mode == lr ]]; then
      finish 0 Done "LR model" "$run-lr" Checks checks/ Next "train_${name}_2nd.command"
    fi
  fi
  step "Check SR generation" $PY scripts/check/04_hr.py --run "$run-sr"
  if [[ $mode == sr ]]; then
    finish 0 Done "SR model" "$run-sr" Checks checks/
  fi
  finish 0 Done "LR model" "$run-lr" "SR model" "$run-sr" Checks checks/
}
