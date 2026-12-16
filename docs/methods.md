# Technical Appendix: Methods, Statistical Checks, and Robustness Audits

This document holds the detailed methodological specifications, statistical protocols, and robustness-check tables backing the essay [*Know When to Fold: When Can You Trust a Co-Folded Pose?*](https://mettafore.github.io/posts/know-when-to-fold/).

---

## A1. Dataset Curation and Top-1 Pose Selection

All analyses derive from the tabular release of *Runs N' Poses* (Zenodo record `18366081`, ~430 MB; notebooks `01_eda.ipynb` and `02_join_and_top1.ipynb`).

- **Model tagging:** Prediction CSVs are tagged by source filename (`af3`, `af3_no_template`, `boltz`, `boltz1x`, `boltz2`, `chai`, `protenix`) rather than the raw `method` column, because both `boltz1x.csv` and `boltz2.csv` store `method = "boltz"`. `rfaa.csv` (~1 pose per target, no 25-pose ensemble) is excluded from the headline comparison.
- **Rescuing blank ligand chain IDs:** Before joining predictions to `annotations.csv` on `(target, ligand_instance_chain)`, blank `ligand_instance_chain` values are backfilled from `ligand_instance_chain_lddt_pli`. This recovers `3,432` proper-ligand pose rows (`44` ligands in `boltz`, `28` in `boltz2`, `15` in `protenix`, and `14` rows in `chai`).
- **Proper-ligand filter and blank similarity values:** We restrict to `ligand_is_proper == True`, dropping `1,209` ion, buffer, and solvent rows from `annotations.csv`. Among the `211` proper ligands with blank `sucos_shape_pocket_qcov`, `76` have `target_system == NaN` (genuinely no pre-cutoff training neighbour) and are assigned `0.0` similarity. The remaining `135` *do* have a matched training neighbour where SuCOS computation failed (`3`–`5` top-1 rows per model) and are excluded rather than imputed as `0.0`.
- **Deterministic top-1 selection:** Each model generates 25 candidate poses per target (`5` seeds × `5` samples). We select the single top-ranked pose per `(model, target, ligand_instance_chain)` using a stable sort: `sort_values(["ranking_score", "rmsd"], ascending=[False, True], na_position="last", kind="mergesort")`.
  - **Note on the tie-breaker:** `rmsd` is computed against the crystal, so breaking `ranking_score` ties by `rmsd` is not a prediction-time rule. Most of the `99` tied rows are alternative chain mappings of the *same* generated sample. An independent verification rebuild found exactly one tie between *different* samples (Chai-1, `7gnc` chain `1.J`, seeds `3941` and `6151`), and both pass, so no binary outcome changes. A cleaner rule would break ties between samples by a prediction-time key such as seed and sample first.
- **Success definition:** Following *Runs N' Poses*, a top-1 pose is graded correct (`1`) if and only if `rmsd < 2.0 Å` and `lddt_pli > 0.8`. See A5 for the alternative-rule check.
- **Score-to-ligand matching uses the reference:** The suffix in `prot_lig_chain_iptm_average_lddt_pli` names the accuracy measure the benchmark used to match predicted chains to reference chains. Switching to the `_rmsd` mapping changes the score on `139` AF3, `83` Boltz-1, `173` Chai-1 and `169` Protenix rows, and flips the `≥ 0.8` decision on `5`, `1`, `1` and `3` rows.

---

## A2. Two-Stage Out-of-Fold Post-Hoc Recalibration

In `notebooks/04_recalibration_and_bootstrap.ipynb` (§1), there are two distinct modeling stages:

1. **Stage 1 (Frozen co-folding models):** Boltz-1, Chai-1, and Protenix were trained on pre-cutoff PDB structures (September 30, 2021; January 12, 2021 for Chai-1). The entire *Runs N' Poses* benchmark (~2,400–2,700 post-cutoff crystals) is their held-out test set. Their weights are never updated.
2. **Stage 2 (Post-hoc calibrator):** To test whether a 1D score-to-probability mapping fixes calibration, we split the *Runs N' Poses* predictions into 5 protein-family folds using `GroupKFold(n_splits=5)` grouped by `cluster`. Across 5 rotations, each calibrator is fitted on 4 folds (roughly `80%` of clusters) and evaluated on the 5th held-out fold. Stacking all 5 held-out fold predictions produces one out-of-fold calibrated probability for every target, held out by the benchmark's `cluster` ID.
   - **Held out by cluster, not by crystal:** `cluster` groups binding pockets. `8`–`10` crystals per model contribute two ligands in different clusters, which can land in different folds. With a two-parameter Platt fit this cannot meaningfully bias results.
   - **Recalibration changes ranking slightly:** Pooled probabilities come from five fold-specific curves, and isotonic regression creates ties, so pooled `ROC-AUC` is not preserved (notebook `04` §4h): Boltz-1 `0.785 → 0.784 / 0.777`, Chai-1 `0.704 → 0.701 / 0.697`, Protenix `0.597 → 0.548 / 0.584` (raw → Platt / isotonic).
   - **Why no separate 6th validation/test split is required:** Neither calibrator tunes hyperparameters on the held-out folds. Platt scaling fits an unregularized 1-feature logistic regression (`LogisticRegression(C=1e6)`, estimating only slope `a` and intercept `b`). Isotonic regression fits Pool Adjacent Violators (`IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")`).
   - **Licence hygiene:** Per AlphaFold 3 Output Terms (non-commercial restriction), `.fit()` is never called on AF3 poses. AF3 is measured only.

### Per-Slice Global Recalibration Results (`prot_lig` `ipTM`)

| Slice | Model | `n` | Actual win rate | Raw mean `ipTM` | Platt mean prob | Platt signed error | Iso signed error | Raw `ECE` | Platt `ECE` | Iso `ECE` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Novel (0–40)** | **Boltz-1** | 379 | `0.174` | `0.431` | `0.368` | `+0.193` | `+0.187` | `0.257` | `0.193` | `0.189` |
| **Novel (0–40)** | **Chai-1** | 403 | `0.159` | `0.382` | `0.500` | `+0.341` | `+0.320` | `0.232` | `0.341` | `0.320` |
| **Novel (0–40)** | **Protenix** | 419 | `0.146` | `0.914` | `0.549` | `+0.403` | `+0.364` | `0.768` | `0.403` | `0.364` |
| **Familiar (80–100)** | **Boltz-1** | 689 | `0.810` | `0.652` | `0.643` | `−0.167` | `−0.160` | `0.164` | `0.168` | `0.160` |
| **Familiar (80–100)** | **Chai-1** | 742 | `0.852` | `0.554` | `0.598` | `−0.253` | `−0.241` | `0.297` | `0.253` | `0.241` |
| **Familiar (80–100)** | **Protenix** | 759 | `0.866` | `0.924` | `0.550` | `−0.316` | `−0.299` | `0.076` | `0.316` | `0.299` |

Pooled overall `ECE` drops to `0.038` / `0.068` / `0.013` (Platt) and `0.021` / `0.021` / `0.052` (Isotonic) for Boltz-1, Chai-1, and Protenix solely through opposite-sign cancellation between Familiar underconfidence and Novel overconfidence.

---

## A3. Tie-Safe Risk–Coverage and Protein-Cluster Bootstrap

### Risk–Coverage Evaluation Rules (`notebooks/03_calibration.ipynb` §3c)

- **Unique confidence thresholds only:** Curves are evaluated strictly at unique confidence values `t` (`kept = conf >= t`), never by row-wise `argsort`. This ensures tied predictions, especially AlphaFold 3's two-decimal `ipTM` scores (such as tied `0.97` poses), are kept or abstained together rather than split arbitrarily.
- **Minimum sample floor (`min_k = 10`):** When computing maximum usable coverage staying at or below a `20%` error ceiling (`cov@20%risk`), candidate cutoffs keeping fewer than `10` predictions are excluded so `1` to `5` lucky top poses cannot claim artificial `0%` risk.

### Protein-Cluster Bootstrap Protocol (`notebooks/04_recalibration_and_bootstrap.ipynb` §2)

Because multiple test ligands can belong to the same protein family (`cluster`), row-wise resampling treats correlated crystals as independent and yields artificially narrow confidence intervals. Each slice with `C` distinct protein clusters is resampled by drawing `C` whole clusters with replacement `B = 1,000` times (`seed = 42`). Reported 95% ranges are the `2.5th` and `97.5th` percentiles across replicates. Oxford's *CORE* study uses a related paired cluster bootstrap on this dataset over PDB entries with `2,000` replicates.

**Read the `cov@20%risk` ranges as descriptive:** The cutoff is chosen on the same outcomes used to score it. In many positive replicates the winning cutoff rests on fewer than `10` distinct original ligands (`293/681` AF3, `106/266` Boltz-1, `4/6` Chai-1, `185/481` Protenix), because repeated clusters inflate `k`. Chai-1's `0.0–0.0%` range hides six positive draws. With `min_k = 20`, novel coverage is `0.0%` for all four models (A5).

| Slice | Model | Ligands (`n`) | Protein clusters (`C`) | Accuracy `[95% CI]` | Overconfidence `[95% CI]` | `ECE` `[95% CI]` | `cov@20%risk` `[95% CI]` |
|---|---|---:|---:|---|---|---|---|
| **Novel (0–40)** | **AF3** | 445 | 304 | `0.274 [0.225, 0.328]` | `+0.481 [+0.428, +0.533]` | `0.481 [0.428, 0.533]` | `2.9% [0.0%, 8.8%]` |
| **Novel (0–40)** | **Boltz-1** | 379 | 261 | `0.174 [0.122, 0.229]` | `+0.257 [+0.217, +0.295]` | `0.257 [0.220, 0.295]` | `0.0% [0.0%, 14.6%]` |
| **Novel (0–40)** | **Chai-1** | 403 | 275 | `0.159 [0.118, 0.200]` | `+0.223 [+0.167, +0.275]` | `0.232 [0.183, 0.283]` | `0.0% [0.0%, 0.0%]` |
| **Novel (0–40)** | **Protenix** | 419 | 285 | `0.146 [0.101, 0.194]` | `+0.768 [+0.724, +0.813]` | `0.768 [0.725, 0.813]` | `2.4% [0.0%, 9.7%]` |
| **Familiar (80–100)** | **AF3** | 792 | 282 | `0.875 [0.836, 0.905]` | `−0.010 [−0.043, +0.029]` | `0.079 [0.053, 0.113]` | `100.0% [100.0%, 100.0%]` |
| **Familiar (80–100)** | **Boltz-1** | 689 | 252 | `0.810 [0.759, 0.849]` | `−0.157 [−0.190, −0.115]` | `0.164 [0.128, 0.197]` | `100.0% [93.5%, 100.0%]` |
| **Familiar (80–100)** | **Chai-1** | 742 | 269 | `0.852 [0.809, 0.885]` | `−0.297 [−0.348, −0.240]` | `0.297 [0.241, 0.348]` | `100.0% [100.0%, 100.0%]` |
| **Familiar (80–100)** | **Protenix** | 759 | 271 | `0.866 [0.836, 0.893]` | `+0.058 [+0.031, +0.087]` | `0.076 [0.053, 0.108]` | `100.0% [100.0%, 100.0%]` |

---

## A4. Stratified Odds Ratios, Raw Protenix Audit, and Crystal `7wdt`

### Mantel–Haenszel Odds Ratios (`notebooks/04` §4b)

To summarize the fixed-`ipTM` drop from Familiar (`80–100`) to Novel (`0–40`) without fitting any parametric model, we stratify predictions into ten right-closed `0.1`-wide `ipTM` bands across `[0, 1]` and compute the pure-counting Mantel–Haenszel odds ratio (`OR_MH = sum(a_k d_k / N_k) / sum(b_k c_k / N_k)`). Inverting `OR_MH` yields `11×` (`Boltz-1` `PL`), `14×` (`Boltz-1` `LP`), `16×` (`AF3`), `26×` (`Chai-1` `PL`), `21×` (`Chai-1` `LP`), and `39×` (`Protenix`) lower odds of a correct pose on novel chemistry inside the same confidence band.

**Cluster-bootstrap ranges and where the weight sits** (notebook `04` §4g, `B = 1,000`, `seed = 42`). The last column is the share of the denominator `sum(b_k c_k / N_k)` that comes from the two bands above `0.8`; it describes denominator contributions only.

| Model | `OR_MH` | 95% cluster-bootstrap range | Denominator share from bands `> 0.8` |
|---|---:|---:|---:|
| AF3 | `15.5` | `10.3 – 23.6` | `72.4%` |
| Boltz-1 | `11.4` | `6.8 – 18.7` | `1.2%` |
| Chai-1 | `25.6` | `15.6 – 40.2` | `10.5%` |
| Protenix | `39.0` | `26.0 – 63.2` | `94.3%` |

**Worked example (AF3, `0.8 < ipTM ≤ 0.9`, matching the estimator's bands):** Familiar `125/156 = 80.1%`, odds `4.03`; Novel `23/97 = 23.7%`, odds `0.31`; single-band ratio `(125 × 74) / (31 × 23) = 13.0`.

### Raw `protenix.csv` Sanity Check (`notebooks/04` §4e)

Audited directly on the untouched Zenodo `protenix.csv` across all `66,822` proper-ligand poses (before any join or top-1 filtering), confirming that Protenix's high-confidence distribution is intrinsic to the raw outputs across every confidence column:

| Raw `protenix.csv` column | Proper poses (`n`) | Failed median | Correct median | `% ≥ 0.80` | All-pose `ROC-AUC` |
|---|---:|---:|---:|---:|---:|
| `prot_lig_chain_iptm_average_lddt_pli` | 66,822 | `0.939` | `0.964` | `89.1%` | `0.608` |
| `prot_lig_chain_iptm_min_lddt_pli` | 66,822 | `0.928` | `0.955` | `84.0%` | `0.598` |
| `lig_prot_chain_iptm_average_lddt_pli` | 66,822 | `0.939` | `0.964` | `89.1%` | `0.608` |
| `ranking_score` | 66,822 | `0.968` | `0.977` | `96.5%` | `0.613` |

### Crystal `7wdt` Top-1 Records (`notebooks/04` §4c)

`NGS` and `NGY` are two anomers of one sulfated sugar, scored as two separate one-ligand tasks on an enzyme with two real binding sites, and Boltz-1 fails both. Without the 3D coordinates we cannot tell a wrong-site hallucination from a reasonable alternative site. Kept here as a record only.

| Model | Chain | Ligand | `prot_lig` `ipTM` | `lig_prot` `ipTM` | `RMSD (Å)` | `lDDT-PLI` | `success` |
|---|---|---|---:|---:|---:|---:|---|
| **af3** | `1.B` | `NGS` | `0.990` | `0.990` | `0.533` | `0.886` | `True` |
| **af3** | `1.C` | `NGY` | `0.990` | `0.990` | `59.774` | `0.000` | `False` |
| **protenix** | `1.B` | `NGS` | `0.987` | `0.987` | `1.203` | `0.837` | `True` |
| **protenix** | `1.C` | `NGY` | `0.989` | `0.989` | `39.054` | `0.000` | `False` |
| **boltz** | `1.B` | `NGS` | `0.481` | `0.815` | `3.392` | `0.690` | `False` |
| **boltz** | `1.C` | `NGY` | `0.459` | `0.804` | `59.170` | `0.000` | `False` |
| **chai** | `1.B` | `NGS` | `0.059` | `0.412` | `0.812` | `0.922` | `True` |
| **chai** | `1.C` | `NGY` | `0.066` | `0.446` | `58.670` | `0.000` | `False` |

---

## A5. Robustness and Sensitivity Checks

### Alternative success rules and `min_k` floor (notebook `04` §4f)

Novel (`0–40`) coverage at `≤ 20%` error under each rule, for `min_k = 5 / 10 / 20`:

| Rule | AF3 | Boltz-1 | Chai-1 | Protenix |
|---|---|---|---|---|
| Joint (`RMSD < 2 Å` and `lDDT-PLI > 0.8`) | `2.9 / 2.9 / 0.0%` | `1.3 / 0.0 / 0.0%` | `0 / 0 / 0%` | `2.4 / 2.4 / 0.0%` |
| `RMSD < 2 Å` only | `2.9 / 2.9 / 0.0%` | `1.3 / 0.0 / 0.0%` | `0 / 0 / 0%` | `2.9 / 2.9 / 0.0%` |
| `lDDT-PLI > 0.8` only | `2.9 / 2.9 / 0.0%` | `1.3 / 0.0 / 0.0%` | `0 / 0 / 0%` | `2.4 / 2.4 / 0.0%` |
| `RMSD < 4 Å` only (pocket-level) | `19.6%` all floors | `24.0%` all floors | `0%` | `10.3%` all floors |

Familiar accuracy stays at `81–96%` and Novel accuracy at `15–52%` under every rule, so the Familiar-to-Novel drop holds. The usable-coverage conclusion holds for pose-level rules and changes for the pocket-level rule.

### Boltz-2 vs. Boltz-1 on shared pairs (notebook `04` §3b, §4g)

Restricted to the `950` `(target, ligand_instance_chain)` pairs evaluated by both models, grouped by `sucos_shape_pocket_qcov_2023`:

| Slice | Pairs (clusters) | Boltz-1 acc | Boltz-2 acc | Overconfidence, Boltz-1 → Boltz-2 | `ECE`, Boltz-1 → Boltz-2 |
|---|---:|---:|---:|---:|---:|
| Novel 2023 | `120 (80)` | `16.7%` | `19.2%` | `+25.8 → +40.7 pts` | `0.258 → 0.423` |
| Familiar 2023 | `331 (113)` | `80.7%` | `90.3%` | `−14.6 → −8.9 pts` | `0.157 → 0.091` |

Paired cluster bootstrap of the novel overconfidence jump: `+14.8 pts [+6.8, +22.3]`. The 2023 similarity axis uses Boltz-2's cutoff, which biases the familiar comparison toward Boltz-2, and it cannot isolate the effect of extra training data. Sensitivity check (notebook `04` §4i): dropping all `28` pairs whose raw `sucos_shape_pocket_qcov_2023` was blank (imputed to `0.0` via `target_system`) leaves `92` strictly non-imputed pairs and **strengthens** the novel overconfidence jump to `+20.2 pts [+10.4, +29.8]` (`+27.3` → `+47.5 pts`), so the reported `+14.8 pts` is conservative.

### Cofactor exclusion (notebook `04` §4c)

Dropping ligands with `≥ 100` similar training CCDs, novel `ROC-AUC` moves AF3 `0.688 → 0.683`, Boltz-1 `0.842 → 0.835`, Chai-1 `0.703 → 0.627`, Protenix `0.627 → 0.685`. Novel overconfidence rises for AF3, Chai-1 and Protenix and falls slightly for Boltz-1 (`+0.257 → +0.243`).
