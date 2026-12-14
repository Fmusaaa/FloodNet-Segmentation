"""Memungkinkan `python -m floodnet_seg ...` (sama dengan perintah `floodnet`)."""

import sys

from floodnet_seg.cli import main

sys.exit(main())
