#!/usr/bin/env python3
"""Run HARDCUT without installing it: python3 run.py list"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from hardcut.cli import main
except ModuleNotFoundError as e:
    if e.name in ("numpy", "cv2"):
        sys.exit("HARDCUT needs two packages: python3 -m pip install numpy opencv-python-headless")
    raise
sys.exit(main())
