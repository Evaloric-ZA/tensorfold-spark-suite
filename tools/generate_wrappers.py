#!/usr/bin/env python3
"""Generate stable per-profile start/stop wrappers from recipes.json."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")/.." && pwd)"
exec "$ROOT/bin/tfspark" {action} {profile} "$@"
"""


def main() -> int:
    catalog = json.loads((ROOT / "recipes.json").read_text(encoding="utf-8"))
    bin_dir = ROOT / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for profile_id in sorted(catalog["recipes"]):
        for action in ("start", "stop"):
            path = bin_dir / f"{action}-{profile_id}.sh"
            path.write_text(TEMPLATE.format(action=action, profile=profile_id), encoding="utf-8")
            path.chmod(0o755)
            generated.append(path.name)
    print("\n".join(generated))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
