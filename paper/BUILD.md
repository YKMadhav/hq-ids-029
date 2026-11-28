# Building the manuscript

`paper.tex` uses the IEEE conference class when `IEEEtran.cls` is installed and falls back to a plain two-column
article otherwise (the fallback is what has been compiled and checked so far; the IEEEtran branch is untested).
To produce the IEEE version: `pip`-free route is `sudo apt install texlive-publishers` (or MacTeX/TeX Live full), then
`cd paper && latexmk -pdf paper.tex`. Check the page count (IEEE conference papers are usually limited to 6-8 pages),
that the wide tables (`\fit`) fit, and replace the author placeholder. Results enter only via
`paper/generated_numbers.tex` and `paper/tab_*.tex`, which `python scripts/generate_paper_numbers.py` regenerates.
Reference details for the arXiv-only entries and all DOIs should be re-checked against the publishers before submission.
