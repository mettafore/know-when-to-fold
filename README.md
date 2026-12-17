# know-when-to-fold

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25301700.svg)](https://doi.org/10.5281/zenodo.25301700)

Confidence calibration and abstention audit for protein–ligand co-folding models (AlphaFold 3, Boltz-1, Boltz-2, Chai-1, Protenix) on the *Runs N' Poses* benchmark.

- **Essay:** [Know When to Fold: When Can You Trust a Co-Folded Pose?](https://mettafore.github.io/posts/know-when-to-fold/)
- **Technical Appendix:** [docs/methods.md](docs/methods.md)

![Same ipTM, different meaning across familiar and novel complexes](figures/fig1_same_score_different_meaning.png)

## Key Findings

- **Fixed-cutoff collapse:** At `ipTM ≥ 0.8`, AlphaFold 3 drops from **88.4%** crystal-match accuracy on familiar complexes (`SuCOS-pocket 80–100`) to **37.8%** on novel ones (`0–40`). Protenix drops from **87.2%** to **15.2%** while still keeping 89% of novel predictions above `0.8`.
- **Same score, different meaning:** Across all four headline models, `ipTM` retains ranking signal (`ROC-AUC 0.63–0.84` on novel targets), yet inside identical `0.1`-wide `ipTM` bands a novel target has **11× to 39× lower odds** of a correct pose (Mantel–Haenszel odds ratio).
- **No threshold rescues pose accuracy on novel chemistry:** Sweeping across all unique `ipTM` thresholds keeps at most **0% to 2.9%** observed coverage on novel predictions at 80% accuracy (`RMSD < 2 Å` and `lDDT-PLI > 0.8`, `min_k = 10`; drops to `0%` at `min_k = 20`).

## Repository Layout

| Path | Contents |
|---|---|
| `notebooks/01_eda.ipynb` | Raw *Runs N' Poses* schema audit, data-hygiene checks, and similarity distributions |
| `notebooks/02_join_and_top1.ipynb` | Deterministic top-1 pose selection, blank chain rescue, and proper-ligand filtering |
| `notebooks/03_calibration.ipynb` | Per-similarity-bin calibration curves, 10-bin ECE, and tie-safe risk–coverage curves |
| `notebooks/04_recalibration_and_bootstrap.ipynb` | 5-fold cluster-grouped Platt/isotonic recalibration, Mantel–Haenszel ORs, protein-cluster bootstrap (`B = 1,000`), Boltz-2 comparison, and robustness checks |
| `scripts/export_figures.py` | Publication figure generator (`figures/*.png`) |
| `docs/essay.md` | Full text of the Part 1 essay (archived alongside code and notebooks) |
| `docs/methods.md` | Detailed methodological specifications, statistical protocols, and full sensitivity tables |

## Reproduce from Scratch

### 1. Environment

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

### 2. Data

Download the tabular *Runs N' Poses* release from [Zenodo 18366081](https://zenodo.org/records/18366081) (~55 MB for the required files; the 40 GB coordinate archive is not required):

```bash
mkdir -p data/raw && cd data/raw
for f in predictions.tar.gz annotations.csv; do
  curl -fL -C - --retry 5 -o "$f" "https://zenodo.org/records/18366081/files/$f?download=1"
done
# Optional (~376 MB, only peeked at in 01_eda.ipynb; not required for 02–04 or figures):
# curl -fL -C - --retry 5 -o all_similarity_scores.parquet "https://zenodo.org/records/18366081/files/all_similarity_scores.parquet?download=1"
cd ../..
mkdir -p data/extracted && tar -xzf data/raw/predictions.tar.gz -C data/extracted
```

All of `data/` is gitignored.

### 3. Run Notebooks & Export Figures

Notebooks use paths relative to `notebooks/`. Launch JupyterLab from the repo root (no extra install needed with `uv`) and run `02_join_and_top1.ipynb` first to generate `data/processed/top1.parquet`, which feeds `03`, `04`, and the figure script (`01_eda.ipynb` is exploratory and optional):

```bash
uv run --with jupyter jupyter lab notebooks/
```

Then regenerate all figures from the repo root:

```bash
uv run python scripts/export_figures.py
```

## Citation

If you use these notebooks or tables, please cite the archived release:

```bibtex
@misc{suneja2026knowwhentofold,
  author       = {Suneja, Luv},
  title        = {Know When to Fold: Confidence Calibration and Abstention Audit for Protein-Ligand Co-Folding Models},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0},
  doi          = {10.5281/zenodo.25301700},
  url          = {https://doi.org/10.5281/zenodo.25301700}
}
```

## Licence & Terms

- Code and analysis notebooks are released under the [MIT License](LICENSE); essay text and figures are **CC BY 4.0**.
- The *Runs N' Poses* benchmark is **CC BY 4.0**; AlphaFold 3 predictions are governed by the [AlphaFold 3 Output Terms](https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md) (non-commercial). AlphaFold 3 outputs are only evaluated here and are never used to fit any calibrator or model.
