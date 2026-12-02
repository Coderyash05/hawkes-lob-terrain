"""Output locations.

Anything derived from LOBSTER data (results, figures, viz JSON, GIFs) goes to
git-ignored locations: LOBSTER's terms forbid publicly disseminating the data
*or* "results, tables, figures, statistics, screenshots, or findings derived
from the Data" without a licence that covers it. Synthetic outputs are public.
"""
from pathlib import Path

PUBLIC_RESULTS = Path("results")
PUBLIC_FIGURES = Path("docs/figures")

PRIVATE = Path("private")                 # git-ignored
PRIVATE_RESULTS = PRIVATE / "results"
PRIVATE_FIGURES = PRIVATE / "figures"

VIZ_DEMO = Path("viz/demo")               # synthetic viz data (committed)
VIZ_REAL = Path("viz/data")               # real-data viz JSON (git-ignored)
