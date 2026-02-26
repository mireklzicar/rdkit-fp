"""Compatibility module for ``python -m rdkit_fp``."""

import sys

from rdfp.cli import main

sys.exit(main())
