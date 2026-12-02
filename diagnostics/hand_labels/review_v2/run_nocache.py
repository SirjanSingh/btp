"""Run a scoring script without letting it write its multi-hundred-MB *_probs.npz cache (the DGX home quota is nearly full).
Usage: python run_nocache.py <script.py> <script args...>"""
import os, runpy, sys
import numpy as np
np.savez_compressed = lambda *a, **k: None
script = os.path.abspath(sys.argv[1])
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name="__main__")
