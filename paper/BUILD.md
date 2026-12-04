# Building the manuscript

`paper.tex` uses the IEEE conference class when `IEEEtran.cls` is installed and falls back to a plain two-column
article otherwise (both branches now compile: IEEEtran (texlive-publishers 2024, 7 pages, no undefined references) and the plain-article fallback (8 pages)).
To produce the IEEE version: `pip`-free route is `sudo apt install texlive-publishers` (or MacTeX/TeX Live full), then
`cd paper && latexmk -pdf paper.tex`. Check the page count (IEEE conference papers are usually limited to 6-8 pages),
that the wide tables (`\fit`) fit, and replace the author placeholder. Results enter only via
`paper/generated_numbers.tex` and `paper/tab_*.tex`, which `python scripts/generate_paper_numbers.py` regenerates.
Reference details for the arXiv-only entries and all DOIs should be re-checked against the publishers before submission.
