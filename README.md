# Does a pretrained ECG foundation model capture cardiac information beyond conventional ECG measurements?

**Team:** [Hasan Murad, Isabel Cameron, Urbana Alam, Hope Bi] | **Course:** BMEN 600 Final Project, [term] 

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO/blob/main/notebooks/04_multilabel_12lead_comparison.ipynb)

## 1. Research question

To what extent does a pretrained ECG foundation model ([ECG-FM](https://github.com/bowang-lab/ECG-FM)) capture information about cardiac abnormalities **beyond** what is represented by conventional ECG measurements?

ECG-FM is kept **frozen** (no fine-tuning) and used only to turn each ECG into a 768-number embedding. For five diagnostic labels (atrial fibrillation, sinus arrhythmia, sinus bradycardia, sinus tachycardia, and Normal ECG) we compare classifiers that differ only in their inputs:

| Model | Inputs |
|---|---|
| **A\*** | conventional rhythm measurements from **all 12 leads** (heart rate and RR-interval variability), best of three learners |
| **B** | ECG-FM embeddings |
| **C** | embeddings + conventional measurements |

The **primary result** is the paired difference in AUPRC between C and A\* (**C − A\***) with 95% patient-level bootstrap intervals. Lead II-only and leads II + V1 baselines are included as references for how the answer changes with baseline strength.

## 2. Dataset

**Shandong Provincial Hospital (SPH) 12-lead ECG database**: 25,770 resting recordings from 24,666 adult patients, 500 Hz, 10 to 60 s, with AHA/ACC/HRS diagnostic statements.

* **Publication:** Liu *et al.* (2022), *Scientific Data* 9:272. https://doi.org/10.1038/s41597-022-01403-5
* **Source and version:** figshare collection v1, https://doi.org/10.6084/m9.figshare.c.5779802.v1
* **Date accessed:** [date]
* **One independent case = one patient.** About 4% of patients have more than one record, so every split is grouped by `Patient_ID`.
* **License:** the article is CC BY 4.0 [confirm the license on the figshare data record]. No account or credentialed access is needed.
* **Pretrained model:** ECG-FM checkpoint `mimic_iv_ecg_physionet_pretrained.pt` ([Hugging Face `wanglab/ecg-fm`](https://huggingface.co/wanglab/ecg-fm); [paper](https://arxiv.org/abs/2408.05178)), run through [fairseq-signals](https://github.com/Jwoo5/fairseq-signals). SPH is not among ECG-FM's documented pretraining sources (MIMIC-IV-ECG and PhysioNet 2021).

## 3. How to access the data

**Raw dataset (public, no login).** Download from the figshare collection above. Direct links (file IDs as of the access date):

| File | Purpose | Link |
|---|---|---|
| `metadata.csv` | patient ID, age, sex, AHA codes, signal length | https://ndownloader.figshare.com/files/34793152 |
| `code.csv` | AHA code descriptions | https://ndownloader.figshare.com/files/32630954 |
| `records.tar` | the 25,770 signals (`.h5`); **large, check the size first** | https://ndownloader.figshare.com/files/32630684 |

Check the archive size first with `wget --spider -S <link> 2>&1 | grep -i length`. The notebooks download the two small label files automatically. `records.tar` is only needed for steps 1 and 3 below.

**Derived inputs (made by this project, not on figshare).** The comparison notebook needs two files. Both can be regenerated from the raw data (steps 1 and 3), or downloaded from [link to shared folder / release].

| File | What it is | Made by |
|---|---|---|
| `sph_ecgfm_all.npz` | one 768-d ECG-FM embedding per record (arrays `ids`, `emb`), about 80 MB | `01_sph_embedding_extraction` |
| `Independent_AFib_Statistical_Report.csv` | per-record heart rate, CV_RR, RMSSD and beat count for each of the 12 leads (`Lead_0` to `Lead_11`, standard order I, II, III, aVR, aVL, aVF, V1 to V6), plus ID, age, sex and AHA codes | `03_afib_statistical_local` |

> Raw signals and embeddings are **not committed** (see `.gitignore`). Do not redistribute the raw data beyond the terms of the dataset license.

## 4. Repository map

```
.
├── README.md                                   # this file
├── requirements.txt                            # packages for the validation + comparison notebooks (CPU)
├── requirements-extraction.txt                 # extra packages for embedding extraction (GPU)
├── .gitignore                                  # keeps raw data, embeddings and caches out of git
├── notebooks/                                  # all analysis code, in workflow order
│   ├── 01_sph_embedding_extraction.ipynb       # preprocess signals + ECG-FM embeddings (Colab, GPU)
│   ├── 02_sph_embedding_validation.ipynb       # audit: alignment, leakage checks, controls (Colab, CPU)
│   ├── 03_afib_statistical_local.[ext]         # conventional features from the 12-lead signals (run locally)
│   └── 04_multilabel_12lead_comparison.ipynb   # MAIN ANALYSIS: models, comparison, all reported tables/figures (Colab, CPU)
├── results/                                    # outputs copied from the notebooks (Section 7)
│   ├── tables/                                 # CSV tables
│   ├── figures/                                # PNG figures
│   └── validation/                             # embedding-validation outputs
├── docs/                                       # [report PDF, methods notes]
└── data/                                       # NOT committed; see "How to access the data"
```

*(`04_multilabel_12lead_comparison.ipynb` was run in Colab as `08_multilabel_12lead`. Adjust names to match your repository.)*

## 5. Software and setup

**Platform and language.** Python 3 in Google Colab (the version is printed by the first cell of each notebook). Steps 2 and 4 run on a free **CPU** runtime; step 1 needs a **GPU** (T4 was used); step 3 runs on a local machine [Python version, OS].

| Notebook | Runtime | Packages |
|---|---|---|
| 01 embedding extraction | Colab GPU | `requirements-extraction.txt` (PyTorch, h5py, huggingface_hub, tqdm) + fairseq-signals |
| 02 embedding validation | Colab CPU | `requirements.txt` (NumPy, pandas, scikit-learn, Matplotlib) |
| 03 conventional features | local | [list the packages the script imports] |
| 04 comparison | Colab CPU | `requirements.txt` |

**Colab setup (all notebooks).**

1. Put the inputs in one Google Drive folder, by default `MyDrive/sph_ecgfm/` (set by `OUT_DIR` in each notebook's configuration cell).
2. Open the notebook in Colab, choose the runtime in the table above (**Runtime → Change runtime type**), then **Runtime → Run all** and approve the Drive pop-up. Drive is mounted before any folder is created.
3. The Colab environment already contains NumPy, pandas, scikit-learn and Matplotlib. For step 1 only, the notebook installs fairseq-signals:

   ```
   !git clone https://github.com/Jwoo5/fairseq-signals.git
   %cd fairseq-signals
   !pip install --editable ./
   ```

   (If the install fails on dependency metadata, run `!pip install pip==24.0` first, then retry; then **Runtime → Restart session**.)

**Local setup (optional).** `pip install -r requirements.txt`, set `OUT_DIR` to a local folder containing the inputs, and open the notebook with Jupyter.

## 6. Run the analysis

Steps 1 to 3 produce the two derived inputs; if you were given them, **skip to step 4**.

1. **Embeddings.** Open `01_sph_embedding_extraction.ipynb` on a GPU runtime. It downloads `records.tar`, z-scores each lead, cuts each record into complete 5-second windows (2,500 samples at 500 Hz), passes them through the frozen ECG-FM encoder, and averages to one 768-d vector per record. Output: `sph_ecgfm_all.npz` (saved in chunks of 2,000 records and merged). [Runtime: ...]
2. **Validation.** Open `02_sph_embedding_validation.ipynb`. It checks that the embeddings are aligned to the right records, that train and test folds share no patients or near-duplicate ECGs, and that control analyses behave as expected. Output: `validation_summary.csv` and two figures.
3. **Conventional features.** Run `03_afib_statistical_local.[ext]` locally with [inputs and command]. Output: `Independent_AFib_Statistical_Report.csv`.
4. **Comparison (main analysis).** Open `04_multilabel_12lead_comparison.ipynb`, confirm the code descriptions printed in section 2 (50 = AF, 23 = sinus arrhythmia, 22 = sinus bradycardia, 21 = sinus tachycardia, 1 = Normal ECG), and **Runtime → Run all**. Defaults: `N_BOOT = 500`, `TUNE = False`, `SEED = 0`; use `N_BOOT = 2000` for final figures. Everything is saved to `OUT_DIR/multilabel_12lead/`; predictions are cached per label so a disconnect only costs the label in progress (`RESUME = False` refits everything). [Runtime: ...]

## 7. Expected outputs

**The primary result, the main tables and the main figures are all generated by `04_multilabel_12lead_comparison.ipynb`** (notebook figure numbers may differ from the report's). After running it, copy the files below from `OUT_DIR/multilabel_12lead/` into `results/tables` and `results/figures`.

| Report item | File | Generated in |
|---|---|---|
| **Primary result: C − A\*, B − A\*, C − B with paired 95% CIs** | `paired_differences.csv` | 04, section 5 |
| **Primary comparison table: A\*, B, C AUPRC with 95% CIs (also AUROC)** | `summary_by_label.csv` | 04, section 5 |
| Cohort table | `table1_cohorts.csv` | 04, section 3 |
| Data-quality figure (feature failures, lead disagreement) | `fig1_data_quality.png`, `per_lead_quality.csv` | 04, section 3 |
| Paired-difference figure | `fig2_differences_by_label.png` | 04, section 6 |
| Baseline strength by number of leads (table, figure) | `lead_effect.csv`, `fig5_baseline_by_number_of_leads.png` | 04, section 6 and 8 |
| Precision-recall curves; AUPRC bars | `fig4_pr_curves_by_label.png`, `fig6_bars_by_label.png` | 04, section 8 |
| F1 scores | `f1_by_model.csv`, `f1_differences.csv`, `fig3_f1_by_label.png` | 04, section 7 |
| Operating points, complementarity, records for expert review | `operating_points.csv`, `complementarity.csv`, `error_analysis_<label>.csv` | 04, section 9 |
| What the embeddings encode | `embedding_probe.csv` | 04, section 9 |
| One-page summary | `final_summary.csv` | 04, section 10 |
| Embedding validation results | `validation_summary.csv`, `validation_fig_*.png` | 02 |
| Embeddings (input) / conventional features (input) | `sph_ecgfm_all.npz` / `Independent_AFib_Statistical_Report.csv` | 01 / 03 |

**Headline values from our run** (AUPRC, 5-fold patient-grouped cross-validation, fixed seed; other library versions may differ slightly). Use these to check a reproduction.

| Label | Records (positives) | A\* | A\* AUPRC | B (embeddings) | C (combined) |
|---|---|---|---|---|---|
| AF | 25,671 (675) | gradient boosting | 0.805 | 0.987 | 0.992 |
| Normal ECG | 25,770 (13,905) | gradient boosting | 0.800 | 0.910 | 0.923 |
| Sinus tachycardia | 25,770 (725) | gradient boosting | 0.962 | 0.946 | 0.951 |
| Sinus bradycardia | 25,770 (2,711) | random forest | 0.963 | 0.944 | 0.951 |
| Sinus arrhythmia | 25,770 (1,553) | gradient boosting | 0.629 | 0.320 | 0.458 |

## 8. Reproducibility notes

* A fixed seed (`SEED = 0`) controls the patient-grouped folds, the bootstrap, and the models, so reruns with the same inputs and package versions should give the same numbers.
* Every split is grouped by patient, and every model within a label uses identical folds.
* The notebooks print package versions in their first cell. [Optional: attach a `pip freeze` snapshot.]
* The conventional baseline is heart rate and RR-interval variability only (no P-wave, PR, QRS, QT or axis features), so describe it as "12-lead rhythm features."

## 9. Submitted version

The version of this repository submitted for grading is:

**Commit:** [full 40-character commit hash]  
**Link:** https://github.com/YOUR-USERNAME/YOUR-REPO/commit/[hash]  
**Tag:** `[final-submission]`

## 10. Responsible use and limitations

* The data were de-identified by the dataset authors; we made no attempt to link records to outside data, and we do not redistribute raw signals or embeddings.
* One hospital, one device, adults only. Labels are cardiologist interpretations converted from Chinese reports by translation rules, so scores measure agreement with those labels, and label prevalences are not population rates.
* ECG-FM was used as a frozen feature extractor: it did not label records or learn from our data.
* Research code only; **not validated for clinical use.**
* [AI-assistance disclosure, if your course requires it.]

## 11. Citation and license

Please cite Liu *et al.* (2022) and the ECG-FM paper (McKeen *et al.*, 2024; arXiv:2408.05178) [confirm the author list]. Code license: [choose, e.g. MIT]. The dataset keeps its own license (see the figshare record).
