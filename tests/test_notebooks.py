"""Tests for the two generated notebooks (src/build_notebook.py).

1. Every highlight code cell is a code cell of the full notebook, in the same order.
2. The highlight uses the full notebook's section titles and stays short.
3. Every number written by hand in markdown matches the value the notebook code computes.

Claims are checked by running the code cells in-process on data/ (about 10-20 seconds).
Run from the project root:  python -m pytest -q tests/
"""
import io
import contextlib
import os
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import build_notebook as bn  # noqa: E402

FULL, HL = bn.notebook("full"), bn.notebook("hl")


def code_cells(nb):
    return [c.source for c in nb.cells if c.cell_type == "code"]


def markdown(nb):
    return "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")


def headings(nb):
    return [line for line in markdown(nb).splitlines() if re.match(r"#{2,3} \d", line)]


def test_highlight_code_is_an_ordered_subset_of_full_code():
    full = iter(code_cells(FULL))
    assert all(any(c == f for f in full) for c in code_cells(HL))


def test_highlight_sections_match_full_titles_and_skip_4_2():
    assert set(headings(HL)) <= set(headings(FULL))
    assert not any(h.startswith("### 4.2") for h in headings(HL))
    assert any(h.startswith("### 4.2") for h in headings(FULL))
    assert "skips Section 4.2" in markdown(HL)


def test_highlight_size_and_style():
    assert len(HL.cells) <= 42 and len(code_cells(HL)) <= 20
    text = markdown(HL)
    assert "!" not in text.replace("![", "")
    assert not re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", text)


def test_no_notebook_reads_the_truth_file():
    for nb in (FULL, HL):
        assert not any("truth" in c for c in code_cells(nb))


def run(nb):
    """Run the code cells of `nb` in one namespace, with no plots shown, and return the namespace."""
    import matplotlib
    matplotlib.use("Agg")
    ns = {"display": lambda *a, **k: None}
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        for src in code_cells(nb):
            if "from IPython.display import display" in src:
                src = src.replace("from IPython.display import display", "")
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(src, "<cell>", "exec"), ns)
    finally:
        os.chdir(old)
    return ns


@pytest.fixture(scope="module")
def namespaces():
    return {"hl": run(HL), "full": run(FULL)}


@pytest.mark.parametrize("c", [c for c in bn.CLAIMS if c["where"] != "readme"], ids=lambda c: c["literal"])
def test_markdown_numbers_match_computed_values(c, namespaces):
    # "hl_from_full": text in the highlight about a result that only the full notebook computes (Section 4.2).
    nb = FULL if c["where"] == "full" else HL
    assert c["literal"] in markdown(nb), "claimed text is not in the markdown"
    assert eval(c["expr"], namespaces["hl" if c["where"] == "hl" else "full"]) == c["literal"]


@pytest.mark.parametrize("c", [c for c in bn.CLAIMS if c["where"] == "readme"], ids=lambda c: c["literal"])
def test_markdown_numbers_taken_from_readme(c):
    readme = (ROOT / "README.md").read_text()
    assert c["literal"] in readme and c["literal"] in markdown(HL)


def srm_recheck_cell():
    return next(c for c in code_cells(FULL) if 'assert not srm["srm_flag"]' in c)


def test_srm_recheck_stops_on_an_unbalanced_table():
    import pandas as pd
    import abkit as ab
    v = pd.DataFrame({"variant": ["control"] * 1200 + ["treatment"] * 1000})
    with pytest.raises(AssertionError, match="Sample ratio mismatch"):
        exec(srm_recheck_cell(), {"v": v, "ab": ab, "nh": bn_nh(), "pd": pd, "SRM_THRESHOLD": 0.001, "display": lambda *a: None})


def test_srm_recheck_passes_a_balanced_table():
    import pandas as pd
    import abkit as ab
    v = pd.DataFrame({"variant": ["control"] * 1000 + ["treatment"] * 1010})
    exec(srm_recheck_cell(), {"v": v, "ab": ab, "nh": bn_nh(), "pd": pd, "SRM_THRESHOLD": 0.001, "display": lambda *a: None})
    assert srm_recheck_cell() in code_cells(HL)


def bn_nh():
    import nb_helpers
    return nb_helpers


# ---------------------------------------------------------------- Colab setup
def test_setup_cell_comes_first_in_both_notebooks():
    first_full, first_hl = code_cells(FULL)[0], code_cells(HL)[0]
    assert first_full == first_hl and "git" in first_full and bn.REPO_URL in first_full


def test_setup_cell_is_a_no_op_from_the_project_root(monkeypatch):
    import subprocess

    def no_clone(*args, **kwargs):
        raise AssertionError("the setup cell tried to clone the repository")

    monkeypatch.setattr(subprocess, "run", no_clone)
    monkeypatch.chdir(ROOT)
    exec(code_cells(FULL)[0], {})
    assert Path.cwd() == ROOT


def test_markdown_links_are_absolute_so_they_work_in_colab():
    for nb in (FULL, HL):
        links = re.findall(r"\]\(([^)]+)\)", markdown(nb))
        assert links and all(link.startswith("https://") for link in links), links
    assert "colab.research.google.com/github" in FULL.cells[0].source and "colab-badge" in HL.cells[0].source
