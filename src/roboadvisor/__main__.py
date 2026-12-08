"""Punto de entrada ejecutable para `python -m roboadvisor`."""

from __future__ import annotations

import sys

from roboadvisor.cli import main

if __name__ == "__main__":
    sys.exit(main())

