# Algorithmic Amplification, Visibility, and Group Dynamics in Immigration Discourse on X

Analysis code accompanying the paper by Kinga Małyska, Hubert Plisiecki, Maria Flakus, Adam Waszkowski, and Artur Pokropek.

## Contents

- `analysis/prepare_data.py`: sample selection, author controls, min-max scaling, and engagement PCA.
- `analysis/score_frames.py`: hero, victim, and threat scores using the fixed encoder and joint ABTT transformation.
- `analysis/models.R`: the seven sequential mixed models, within/between-author model, four engagement-component models, and diagnostics.
- `analysis/inference.R`: author-clustered CR2 inference and Satterthwaite degrees of freedom for coefficients and marginal slopes.
- `analysis/outputs.py`: descriptive and coefficient tables and Figures 1 and 2.
- `frame_seeds.json`: the Polish framing seeds.
- `config.json`, `requirements.txt`, and `renv.lock`: analysis settings and package versions.
- `tests/`: data-preparation and inference checks.

## Data

Input data, the derived analytical dataset, and saved results are not included. Running the workflow requires:

1. A tweet CSV containing `id`, `author_id`, `text`, `text_cleaned`, `downloaded_at`, `retweet_count`, `reply_count`, `like_count`, `quote_count`, `impression_count`, `Fear`, and `Anger`.
2. An author-profile JSON object keyed by author ID, with follower counts at `data.public_metrics.followers_count`.

`text_cleaned` and the fear and anger scores must already be present in the input. The workflow begins with these supplied measurements. The paper describes the emotion scores as outputs of the Polemo Intensity Model.

## Installation and execution

Use Python 3.12 and R 4.6.1. Run commands from this directory. `Rscript` must be on the PATH.

```sh
python -m venv .venv 
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the packages and download the fixed encoder snapshot:

```sh
python -m pip install -r requirements.txt
Rscript --vanilla setup.R
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', revision='86741b4e3f5cb7765a600d3a3d55a0f6a6cb443d')"
python -X utf8 run.py --tweets /path/to/tweets.csv --profiles /path/to/profiles.json --device cpu
```

`setup.R` restores the R package versions in `renv.lock` into `.r-library`. `requirements.txt` specifies Python package versions. The paper's original PyTorch installation used CUDA 12.8; the default command above uses CPU execution. GPU execution requires a compatible PyTorch installation and `--device cuda`. Use `--rscript /path/to/Rscript` if R is not on the PATH.

The workflow runs preparation, frame scoring, models, and outputs in order. Each stage writes its console output to `logs/` and stops the workflow on failure. Execution creates `data/`, `cache/`, `results/`, and `logs/`; these directories are excluded from version control. `data/prepared.csv` retains tweet text, while `data/analysis.csv` contains the derived measurements without tweet text.

## Manuscript outputs

All paths below are relative to `results/` and are generated during execution.

| Paper content | Output |
| --- | --- |
| Sample exclusions and engagement PCA | `data_preparation.json`, `exclusions.csv` |
| Framing encoder, seeds, and truncation counts | `framing.json` |
| Table 1: descriptive statistics | `descriptives.csv` |
| Baseline results and Table 2: primary coefficients | `coefficients.csv`, `coefficient_table.csv` (select `baseline` or `primary`) |
| Figure 1: primary framing slopes | `figures/framing_slopes.png` and `.pdf`; `marginal_curves.csv` |
| Primary slopes at 0 and 1,000 impressions | `marginal_effects.csv` |
| Table 3 and Appendix A: within/between-author coefficients | `within_between_coefficients.csv`, `within_between_terms.csv` |
| Table 4 and Appendix B: engagement-component coefficients | `component_coefficients.csv` |
| Figure 2: component framing slopes | `figures/component_framing_slopes.png` and `.pdf`; `component_marginal_curves.csv` |
| Null-model ICC, model fit, model comparisons, and Appendix C diagnostics | `models.json`, `diagnostics/` |
| R execution environment | `R_session.txt` |

`coefficients.csv` retains numerical precision for all 12 models. `coefficient_table.csv` is its rounded presentation version, including degrees of freedom. Tables 3 and 4 use the interaction rows from the respective complete coefficient files. Fitted models are saved in `cache/models.rds`.

All models use maximum likelihood. Coefficient and slope intervals use author-clustered CR2 covariance and Satterthwaite degrees of freedom; p-values are unadjusted and intervals are pointwise. The primary specification includes quadratic exposure and linear framing-by-exposure interactions.

## Checks

```sh
python -X utf8 -m unittest discover -s tests -p "test_*.py"
Rscript --vanilla tests/test_inference.R
```
