# Building the manuscript

`paper.tex` uses the IEEE conference class when `IEEEtran.cls` is installed and
falls back to a plain two-column article otherwise. On 2027-01-02 the committed `paper.pdf` was an IEEE-mode build of
21 pages, above the usual 6-8 page conference limit, and a fallback build had 22 pages with no undefined
references. To produce the IEEE version, install
MacTeX/TeX Live (or `texlive-publishers` on Debian-based systems), then run
`cd paper && latexmk -pdf paper.tex`. The `\fit` helper uses `graphicx` to
shrink only tables that exceed their available width; no extra table package is
needed. Check the page count (IEEE conference papers are usually limited to
6-8 pages), confirm the wide tables fit, and verify that the populated author
name and affiliation are the intended submission details; do not substitute
an invented identity. Results enter only via `paper/generated_numbers.tex`
and `paper/tab_*.tex`, which `python scripts/generate_paper_numbers.py`
regenerates.
Reference details for the arXiv-only entries and all DOIs should be re-checked against the publishers before submission.
