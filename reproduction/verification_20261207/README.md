# Reproduction checks and waveform verification

Use the [versioned code and feature deposit](https://doi.org/10.5281/zenodo.23618598) (version 2026.10.24, ZIP MD5 `de41077fd1a2553d14767af5fef45ee4`). Run `sha256sum -c SHA256SUMS.txt` at the extracted deposit root.

The verification run used Python 3.12.16 with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, and Matplotlib 3.10.8. For RAR decompression, install system libarchive and the Python package libarchive-c 5.3.

From this directory, replace DEPOSIT with the absolute path to the extracted deposit root:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python review_analysis.py DEPOSIT --out results
python forecast_composite.py DEPOSIT --out results
python policy_contrasts.py DEPOSIT --out results
python analysis/build_tables.py DEPOSIT --out tables
python analysis/equilibrium_sensitivity.py DEPOSIT --out results
```

The fresh run verified 755 internal files and regenerated thirteen LaTeX tables, including three generated after rerunning the deposited paired-robustness analysis. The 696 paired comparisons reuse the deposited path-level inputs and fixed policies.

## Raw-waveform checks

Download [IMS.zip from NASA Open Data](https://data.nasa.gov/dataset/ims-bearings) and extract `IMS/3rd_test.rar`. Its SHA-256 is `01e9ec83c6c55adc0300a20003a261f9a2ac2b714aae4984050325e589252bc8`.

```bash
python verify_ims_set3.py 3rd_test.rar DEPOSIT --out results
```

All 6,324 waveform fingerprints and times matched the reference manifest. The 4,448th snapshot matches the cutoff in the source README. Maximum absolute discrepancy across the deposited features of all four channels was 2.46e-9.

For the [Paderborn source archives](https://doi.org/10.5281/zenodo.10868257), run the deposit's extractor on a working copy to preserve the immutable deposit:

```bash
python DEPOSIT/reviewer_revision/code/uncentered_upb.py \
  --research-root DEPOSIT/historical/IDT_PHM_Research_20261013
```

All 14,297 member fingerprints across ten tested bearings matched the reference. Maximum absolute feature discrepancy was 1.78e-15. The verification table records the errors by bearing. Original dataset terms and attribution apply.
