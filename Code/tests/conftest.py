"""
conftest.py – Make the Code/ directory importable by pytest.
"""
import sys
from pathlib import Path

# Add the Code/ directory to sys.path so we can `import MPO_from_CS_full_cliffords`
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
