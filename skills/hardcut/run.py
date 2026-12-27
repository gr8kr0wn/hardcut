#!/usr/bin/env python3
"""Run HARDCUT without installing it: python3 run.py list"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from hardcut.cli import main
except ModuleNotFoundError as e:
    if e.name in ("numpy", "cv2", "PIL"):
        sys.exit("HARDCUT needs three packages: python3 -m pip install numpy opencv-python-headless pillow onnxruntime")
    raise
sys.exit(main())
