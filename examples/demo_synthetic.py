"""Run the validation gauntlet on synthetic trial grids with known ground truth.

    python examples/demo_synthetic.py

Zero-edge grid: every configuration is pure noise, so the best candidate must not PASS.
Planted-edge grid: the edge grows with TP_reward, so the gauntlet should rate the best candidates higher.
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_validation import make_store  # noqa: E402
from utils.validation import run_validation  # noqa: E402
from utils.validation.trial_store import load_trial_store, save_trial_store  # noqa: E402

for label, structured in (("ZERO-EDGE grid (pure noise)", False), ("PLANTED-EDGE grid", True)):
    print(f"\n##### {label} #####")
    folder = save_trial_store(*make_store(structured, seed=1), os.path.join(tempfile.mkdtemp(), "store"))
    run_validation(load_trial_store(folder), {"top_k": 3}, output_path=os.path.join(folder, "validation.xlsx"))
