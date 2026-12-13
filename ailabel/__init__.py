"""ailabel: a small toolkit to label AI-generated images and check labels.

Three layers, as the EU Code of Practice on marking AI content suggests:
  1. Content Credentials (C2PA): signed metadata inside the file.
  2. An invisible watermark in the pixels that survives re-saving and resizing.
  3. A fingerprint log so pictures can be matched even when 1 and 2 are lost.
Plus an optional visible "AI-generated" badge.

Prototype only: not legal advice and no guarantee of compliance.
"""
from .core import LabelOptions, check, label  # noqa: F401

__version__ = "0.1.0"
