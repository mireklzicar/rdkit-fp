"""Compatibility alias for rdfp.

Prefer importing from ``rdfp`` directly.
"""

from __future__ import annotations

import warnings

from rdfp import *  # noqa: F403
from rdfp import __all__ as _rdfp_all
from rdfp import __version__

warnings.warn(
    "`import rdkit_fp` is deprecated; use `import rdfp` instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [*_rdfp_all, "__version__"]
