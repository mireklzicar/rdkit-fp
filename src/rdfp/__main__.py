"""Allow ``python -m rdfp`` to invoke the CLI."""

import sys

from rdfp.cli import main

sys.exit(main())
