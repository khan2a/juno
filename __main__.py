"""Allow `python -m juno` to start the Juno CLI."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__:
    from .cli import main
else:
    repository_root = Path(__file__).resolve().parent.parent
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))
    from juno.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
