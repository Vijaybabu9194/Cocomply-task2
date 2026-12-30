#!/usr/bin/env bash
set -euo pipefail
.venv/bin/python -m mlx_lm lora --config configs/lora_config.yaml

