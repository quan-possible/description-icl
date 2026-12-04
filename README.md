# Is a Description Worth a Thousand Demonstrations?

*Specificity and Reliability of Task Descriptions in In-Context Learning*

The paper, the MSc thesis built from it, and everything both are built from. A task description's
*effective sample size* (ESS) is the number of demonstrations that lower a predictor's error as much as
the description does; the paper computes it for the Bayes-optimal predictor in in-context linear
regression, then measures it for meta-trained Transformers and pretrained language models.

## Layout

| Path | What it holds |
| --- | --- |
| `docs/paper/` | `paper.tex` (ICML 2026 style), `refs.bib`, and the built `paper.pdf`; its figures are in `figs/` and its tables in `tables/` and `tables_polished/` |
| `docs/paper/figs/` | Figure scripts and their outputs; `paper_style.py` is the shared figure style |
| `docs/thesis/` | The University of Alberta MSc thesis built from the paper: `thesis.tex` (`ualberta` class, PDF/A), `front/`, `chapters/`, `extra.bib`, and the built `thesis.pdf`; it reads figures, tables, and `refs.bib` from `docs/paper/` and `results/` |
| `results/theory-check/` | Numerical checks of the theory of Sections 3 and 4 at other dimensions and baseline variances |
| `results/rq3-meta-trained/` | The meta-trained Transformers of Section 5.1 and Appendix B (Figure 3); see its `README.md` |
| `results/llm-test/` | The language-model experiments of Section 5.2 and Appendix C (Figure 4): prompts, replies, scores, and the scripts that write the tables. `extension/` holds the scores and scripts for the eight models compared in Section 5.2; the folder's `README.md` describes the first run, on 2,000 tasks, of which Appendix C.9 reports a part |
| `results/filing-policy/` | The message-sorting experiment of Section 5.2 and Appendix C.8; see its `README.md` |
| `src/description_icl/`, `tests/` | The library behind the meta-trained networks |

## Build

```bash
uv sync
uv run pytest
cd docs/paper && latexmk -pdf paper.tex
cd ../thesis && latexmk -pdf thesis.tex
```

The figures and tables are checked in, so the two `latexmk` commands rebuild both documents as they are.
To redraw a figure, run its script in `docs/paper/figs/`:

| Figure | Script |
| --- | --- |
| 1, the overview | `latexmk -pdf overview_sq.tex` |
| 2, Bayes-optimal ESS | `ess_curve_sq.py` and `ess_n_sq.py` recompute the values (minutes); `ess_figure.py sq` draws them |
| 3, meta-trained Transformers | `networks_figure.py`; `networks_ess_n.py` draws the appendix's figure |
| 4, language models | `llm_figure.py`; `llm_error_figure.py` draws the appendix's figure |

The scripts that score the models and write the tables are described in each results folder's `README.md`.
The paper scores squared error; `ess_curve.py`, `ess.pdf`, and `overview.tex` are log-loss versions from
an earlier draft, and neither document uses them.
