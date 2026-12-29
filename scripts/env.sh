#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export WANDB_MODE=disabled WANDB_DISABLED=true HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
DATA="$ROOT/artifacts/data"
MODELS="$ROOT/artifacts/base"
RUNS="$ROOT/runs"
export FLORES_REFS="$DATA/mt/ref" ARC_DATA="$DATA/m_arc"
case "${1:-}" in
  llama|bloom|ped|ped_lp|mt) tag=$1 ;;
  *) echo 'Pass llama, bloom, ped, ped_lp or mt and GPU IDs' >&2; exit 2 ;;
esac
GPU_ID=${2:-0}
[[ $GPU_ID =~ ^[0-9]+(,[0-9]+)*$ ]] || exit 2
PORT=${MASTER_PORT:-29500}
ADAPTER=${ADAPTER_DIR:-$ROOT/artifacts/adapters/$tag}
BASE_MODEL="$MODELS/Llama-2-7b-hf"
if [[ $tag == bloom ]]; then BASE_MODEL="$MODELS/bloom-7b1"; fi
require_pip() { [[ $tag == llama || $tag == bloom ]] || { echo 'Use llama or bloom' >&2; exit 2; }; }
require_file() { [[ -s $1 ]] || { echo "Missing $1" >&2; exit 1; }; }
