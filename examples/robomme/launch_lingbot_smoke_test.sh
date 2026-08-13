#!/usr/bin/env bash

set -euo pipefail

LINGBOT_HOST="${LINGBOT_HOST:-127.0.0.1}"
LINGBOT_PORT="${LINGBOT_PORT:-29536}"
EPISODE_ID="${EPISODE_ID:-0}"
NUM_ENV_STEPS="${NUM_ENV_STEPS:-1}"

python examples/robomme/lingbot_eval.py \
    --host "${LINGBOT_HOST}" \
    --port "${LINGBOT_PORT}" \
    --episode-id "${EPISODE_ID}" \
    --num-env-steps "${NUM_ENV_STEPS}"
