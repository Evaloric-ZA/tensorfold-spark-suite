#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/bin/tfspark" start qwen3.8-flash-next-nvfp4-tp2 "$@"
