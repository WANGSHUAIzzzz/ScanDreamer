#!/usr/bin/env bash
# Usage: [SEED=0] [NUM_ENVS=16] [PORT=6100] [SIM_ARGS="options of sim_server.py"] \
#          bash train.sh LOGDIR [options of train.py]
set -e
LOGDIR=${1:?usage: bash train.sh LOGDIR [options of train.py]}
shift
case " $* " in
  *" --logdir"* | *" --seed"* | *" --num-envs"* | *" --port"*)
    echo "train.sh: set LOGDIR, SEED, NUM_ENVS and PORT as in its usage line" >&2
    exit 1 ;;
esac
: "${OMNI_KIT_ACCEPT_EULA:?set it to YES to accept the license of Isaac Sim}"
SEED=${SEED:-0}
PORT=${PORT:-6100}
NUM_ENVS=${NUM_ENVS:-16}

cd "$(dirname "${BASH_SOURCE[0]}")"
source "$(conda info --base)/etc/profile.d/conda.sh"
export NUMPY_MADVISE_HUGEPAGE=0  # no huge pages for NumPy arrays, as in the paper's runs
mkdir -p "$LOGDIR"
rm -f "$LOGDIR/sim.log"

conda activate scandreamer-sim
echo "Starting the simulator, see $LOGDIR/sim.log"
python -u sim_server.py --seed "$SEED" --num-envs "$NUM_ENVS" --port "$PORT" \
  --episode-log "$LOGDIR/episodes.jsonl" ${SIM_ARGS:-} > "$LOGDIR/sim.log" 2>&1 &
SIM=$!
trap 'kill -9 $SIM 2> /dev/null || true' EXIT

until grep -qs "Simulator ready" "$LOGDIR/sim.log"; do
  if ! kill -0 $SIM 2> /dev/null; then
    tail -n 30 "$LOGDIR/sim.log"
    exit 1
  fi
  sleep 2
done

conda activate scandreamer
export PYTHONPATH="$PWD/third_party/dreamerv3"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.5}
python train.py --logdir "$LOGDIR" --seed "$SEED" --num-envs "$NUM_ENVS" --port "$PORT" "$@"
