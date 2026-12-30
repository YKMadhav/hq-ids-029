import json
from pathlib import Path

import pandas as pd

from scripts.generate_uc029_tables import RESULTS, outputs

ROOT = Path(__file__).resolve().parents[1]


def test_committed_table_and_macros_match_results():
    table, macros = outputs(pd.read_csv(RESULTS))
    assert (ROOT / "paper/tab_uc029_multi.tex").read_text() == table
    assert (ROOT / "paper/uc029_numbers.tex").read_text() == macros


def test_notebook_standardises_on_the_log_scale():
    nb = json.loads((ROOT / "uc029/kaggle_corrected/uc029_all_datasets_corrected.ipynb").read_text())
    code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "mu=fit[cols].mean()" not in code
    assert "ref=lg(fit[cols]" in code
