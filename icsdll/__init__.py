# icsdll/__init__.py

# Copyright (c) Christoph Gohlke
# SPDX-License-Identifier: BSD-3-Clause
# See LICENSE file in the project root for details.

from .icsdll import *
from .icsdll import __all__, __doc__, __version__

# constants are repeated for documentation

__version__ = __version__
"""Icsdll version string."""

API = API
"""Public instance of :py:class:`IcsDll` for accessing the ICSx64 DLL."""
