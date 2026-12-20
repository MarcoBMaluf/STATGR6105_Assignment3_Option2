# Report: reproducing `dWasserstein` from the ledger alone

**Paper:** Wasserstein Distributional Learning via Majorization-Minimization (no link recorded; the PDF was uploaded).
**Compared with:** https://github.com/TZstats-Columbia/WDL_MM_CTL, commit b33034e (`lib/WDL.py`, `dWasserstein`).
**Blind:** yes. Only method_digest.md, code-map.md and source.json were read before the freeze.

## Frozen score
**1 of 8 cases match** the authors' code (rtol 1e-4). The only match is K=1, where interpolation is near-exact.

## Paper number (Table 1, row 1, col 1: omega=0.1, WDL, nested 5-fold CV)
Paper: test loss 0.05, R^2 0.9. Ours (shrunk experiment): loss 0.0553, R^2 0.9058. Within the agreed 10% (of our value): yes for both (loss differs by 0.0053 against a limit of 0.0055).
The authors' own function under the same settings gives identical numbers (0.055331 / 0.905799). Caveat: the experiment was shrunk (K=2, lr=0.1, at most 100 iterations, 50 bisection steps instead of 200) because the frozen function is about 12x slower than the authors'. With one grid point and an iteration cap that was always reached, the loss function never changed the outcome, so this check is **not sensitive** to my function. The paper's values are rounded, and the notebook runs one dataset (seed 2022) while the digest mentions 500 replications.

## Was the ledger enough for this function?
**Partly.** The formula is right in outline (quantile via qgmm1d, mean of the p-th power, 1/p), but I filled six gaps from general knowledge (gaps.md), and two of them changed results: the quantile inversion method and the absolute value.

## Ledger items to fix
- **C-WDL-DWASSERSTEIN_FORMULA**: add the `q` argument (quantile levels, i/100 in the experiments), say there is no absolute value (valid only for even p), and note the result can be negative or nan for odd p.
- **New item for `qgmm1d`** (lib/WDL.py:14-23): sorted per-component ppf grid, mixture CDF on that grid, `np.interp`; not an exact inversion.
- C-THM-INTERPOL_MONOTONIC does not cover this and should not be read as if it did.

## Limits
One function, one attempt. The model may have seen the paper or code in training. The paper check was shrunk and is insensitive to this function. Table 1 setting: the authors' notebook defaults to setting 4 (omega=1); setting_1 is omega=0.1.
