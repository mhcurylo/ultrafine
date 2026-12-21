"""Self-agreement invariance suite (not a performance benchmark). Usage:

    bench/.venv/bin/python bench/test_invariance.py --dataset scifact -k 10 [--limit N] [--out PATH]
"""

from __future__ import annotations

import sys

if __name__ == "__main__":
    from invariance.cli import main

    sys.exit(main())
