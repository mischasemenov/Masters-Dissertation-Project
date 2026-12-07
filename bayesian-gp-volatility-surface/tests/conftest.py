import os
import sys

# The pipeline scripts import each other by module name (e.g. "03_prior_model"),
# so the code folder must be importable.
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
