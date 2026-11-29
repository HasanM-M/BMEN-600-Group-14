# AFib Statistical Feature Extraction

**Notebook:** `03_afib_Statistical_Local.ipynb` **Project:** BMEN600 – Group 14

**This README file contains information only for setup and running the above mentioned .ipynb file for conventional feature extraction for this project. Information on running the other .ipynb files can be seen in the main branch README**

Extracts per-lead heart rate, CV of R-R intervals and RMSSD from every 12-lead ECG in the SPH dataset, and exports a feature table for later steps.

> **About the "AFib" naming:** This notebook was first written for AFib detection, so the notebook, functions and output files have "AFib" in their names. The features themselves are general heart-rate-variability measures, and later steps of the project used them for other rhythm classes as well. The names were kept so that existing scripts that load these files still work.

> **Note:** The other programs in this group project run on **Google Colab**. **This notebook runs in Jupyter on a local computer** (Linux, macOS or Windows). Do not run it in Colab.

> **Tested on:** Pop\!\_OS (Linux, GNOME desktop) with JupyterLab in a Python virtual environment. The macOS and Windows instructions below have not been tested. If you have problems on those systems, compare your setup with this one.

---

## 1\. Setup

Requires Python 3.9+ and about 5 GB of free disk space. `~` means your home folder (`C:\Users\<username>` on Windows).

### Create the virtual environment (first time only)

**Linux / macOS:**

```sh
mkdir -p ~/project600 && cd ~/project600 && python3 -m venv .venv
```

**Windows (PowerShell):**

```powershell
mkdir "$HOME\project600" -Force; cd "$HOME\project600"; py -m venv .venv
```

&nbsp;

### Activate it (every new terminal)

**Linux / macOS:**

```sh
cd ~/project600 && source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
cd "$HOME\project600"; .venv\Scripts\Activate.ps1
```

&nbsp;

### Install the packages (with the venv active)

**All OSes:**

```sh
pip install jupyterlab h5py neurokit2 numpy pandas scipy matplotlib tqdm ipywidgets joblib openpyxl
```

---

## 2\. Data setup

1. Create a `SPH_DATA` folder inside `project600`.  
2. From the SPH dataset's figshare collection, download `metadata.csv` and `records.tar.gz` **directly into `project600/SPH_DATA/`**. Cite the dataset as shown on that page: [https\://springernature.figshare.com/collections/\_/5779802](https://springernature.figshare.com/collections/_/5779802)  
3. Extract the records inside `SPH_DATA`. The archive is **not** gzip-compressed, so use `tar -xf` (not `-xzf`). It already contains a `records/` folder.

**Linux / macOS:**

```sh
cd ~/project600/SPH_DATA && tar -xf records.tar.gz
```

**Windows (PowerShell):**

```powershell
cd "$HOME\project600\SPH_DATA"; tar -xf records.tar.gz
```

&nbsp;

4. Count the record files. This should print about **25,770**. Once the count is right, `records.tar.gz` can be deleted.

**Linux / macOS:**

```sh
ls records | wc -l
```

**Windows (PowerShell):**

```powershell
(Get-ChildItem records -Filter *.h5).Count
```

&nbsp;

Resulting layout:

```
project600/
├── .venv/
├── AFib_Statistical_Local.ipynb
├── README.md
└── SPH_DATA/
    ├── metadata.csv
    └── records/          # A00001.h5 ... (each: 'ecg', shape 12 × 5000, 500 Hz)
```

---

## 3\. Running the notebook

1. Activate the venv (Section 1), then start Jupyter. Keep the terminal open while the notebook runs.

   **All OSes:**

```sh
jupyter lab AFib_Statistical_Local.ipynb
```

2. **Optional test run:** `TEST_LIMIT` in the **Step 4** cell is set to `None`, which processes the full dataset. To try a smaller run first, set it to any number of records (for example `TEST_LIMIT = 200`). The test prints an estimated time for the full dataset, and its output is saved with a `_TEST` suffix. Set it back to `None` before the full run.

3. In the browser, click **Run → Run All Cells**.

4. Check the **Step 1** output. Every path should say `OK`. If one says `MISSING`, set `BASE_DIR` to your data folder (on Windows, use `r'C:\...\SPH_DATA'`) and run all cells again.

| Setting | Cell | Current value | Meaning |
| :---- | :---- | :---- | :---- |
| `BASE_DIR` | Step 1 | `~/project600/SPH_DATA` | Data folder |
| `TEST_LIMIT` | Step 4 | `None` | Records to process (`None` \= all, or any number for a test run) |
| `N_JOBS` | Step 4 | `-2` | CPU cores (`-1` \= all, `-2` \= all but one) |

Records that fail are skipped. Step 4 prints the first 10 errors, and the full list is in the `errors` variable.

---

## 4\. Method

For each record and each of the 12 leads:

1. Bandpass filter: 4th-order zero-phase Butterworth, 0.05–150 Hz. For patients with `Age < 18`, 0.05–250 Hz (capped at 0.99 × Nyquist).  
2. Z-score normalization.  
3. R-peak detection: `nk.ecg_clean` and `nk.ecg_peaks` (method `'neurokit'`).  
4. Metrics, if there are at least 4 beats: mean HR (`nk.ecg_rate`), CV\_RR (SD ÷ mean R-R), RMSSD (ms) and beat count. Otherwise HR, CV\_RR and RMSSD are set to 0\.

The threshold classifier (`evaluate_afib_statistically`) is defined but **commented out**. This notebook exports raw features only.

---

## 5\. Output

Saved in `SPH_DATA/`:

- `Independent_AFib_Statistical_Report.csv`: use this one in later steps.  
- `Independent_AFib_Statistical_Report.xlsx`: the same data, for reading by eye.

There is one row per `ECG_ID`. The columns are all metadata columns, then:

| Columns | Description |
| :---- | :---- |
| `Is_Child_Filtered` | `True` if the 250 Hz filter was used |
| `HR_Lead_0`–`HR_Lead_11` | Mean heart rate (bpm) |
| `CV_RR_Lead_0`–`CV_RR_Lead_11` | Coefficient of variation of R-R intervals |
| `RMSSD_Lead_0`–`RMSSD_Lead_11` | RMSSD (ms) |
| `Beats_Lead_0`–`Beats_Lead_11` | Detected R-peaks |

- **NaN** in every feature column: the file was missing or couldn't be processed.  
- **0** in HR, CV\_RR or RMSSD: fewer than 4 beats were detected. Treat these as missing.

**Lead index (starts at 0, standard order; confirm against the SPH documentation):**

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| I | **II** | III | aVR | aVL | aVF | V1 | V2 | V3 | V4 | V5 | V6 |

Lead II, the usual single-lead choice, is **index 1**.

---

## 6\. Using the output in later (Colab) steps

1. Upload `Independent_AFib_Statistical_Report.csv` to the project's `.../SPH_DATA/` folder in Google Drive. Don't upload the `_TEST` files.  
2. Load it in Colab:

```py
from google.colab import drive
import pandas as pd, numpy as np, os

drive.mount('/content/drive')
base_dir = '/content/drive/MyDrive/.../SPH_DATA/'   # replace ... with your Drive path
features = pd.read_csv(os.path.join(base_dir, 'Independent_AFib_Statistical_Report.csv'), index_col='ECG_ID')

feat_cols = [c for c in features.columns if c.startswith(('HR_Lead_', 'CV_RR_Lead_', 'RMSSD_Lead_'))]
features[feat_cols] = features[feat_cols].replace(0, np.nan)   # < 4 beats -> missing

lead_ii = features[['HR_Lead_1', 'CV_RR_Lead_1', 'RMSSD_Lead_1']]   # Lead II only (3 columns)
all_leads = features[feat_cols]                                     # all 12 leads (36 columns)
```

Join the table to labels or other tables on `ECG_ID`. If this notebook is re-run, upload the new CSV and re-run the downstream steps.

**Downstream scripts:**

…&nbsp;

---

## 7\. Troubleshooting

| Problem | Fix |
| :---- | :---- |
| `MISSING` in Step 1 | Set `BASE_DIR` to your data folder |
| `NameError: metadata_df` | Cells were run out of order. Use **Run → Run All Cells** |
| `not in gzip format` | Use `tar -xf`, not `tar -xzf` |
| `ModuleNotFoundError` / `jupyter` not found | Activate the venv and re-run `pip install` |
| Windows: *"running scripts is disabled"* | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell |
| Windows: `python` not found | Use `py`, or install Python from python.org with **"Add to PATH"** ticked |
| Windows: `tar` not recognized | Extract with 7-Zip into `SPH_DATA` |

&nbsp;
