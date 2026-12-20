# Ledger feedback: dWasserstein (frozen score: 1 of 8)

| what failed | what went wrong | ledger ids | likely cause |
|---|---|---|---|
| k2_basic_p2, k2_separated_p2, k3_p2, n_small_5, skewed_weights_shifted (differences 0.03% to 1.7%) | The authors' `qgmm1d` does not invert the mixture CDF exactly. It builds a candidate grid from each component's `norm.ppf(q)`, sorts it, evaluates the mixture CDF there, and linearly interpolates (`np.interp`). My bisection inverted the CDF exactly. The gap is largest for small n (n=5: 1.7%). | C-WDL-DWASSERSTEIN_FORMULA (quote only shows the call `qgmm1d(q, mu, sigma, pi)`); code-map lines 26-37; no item for lines 14-23 | **missing from the ledger** |
| k2_p1 (expected -0.0476, got 0.1456) | The authors take no absolute value: `np.mean((ppf_gmm - x)**p) ** (1/p)`. For p=1 this is the signed mean difference, which can be negative. I added `abs` from general knowledge. | C-WDL-DWASSERSTEIN_FORMULA | **ledger unclear** (it says "the difference"; the quote has no abs) |
| k2_p3 (expected nan, got 0.4175) | Same cause: a negative mean raised to 1/3 gives nan. The authors' function is only valid for even p. | C-WDL-DWASSERSTEIN_FORMULA | **ledger unclear**; the authors' code is arguably the one that is wrong for odd p |
| Signature | The authors' function takes the quantile levels `q` as an argument (`dWasserstein(x, mu, sigma, pi, q, p=2)`). The ledger describes only x, mu, sigma, pi. I guessed the levels inside the function. In `reference.py` I passed the same guess, so the choice of levels was **not** tested by this comparison. | C-WDL-DWASSERSTEIN_FORMULA | **missing from the ledger** |
| k1_single_gaussian_p2 (matched) | Interpolation is near-exact for K=1, so this match says little about the rest. | n/a | n/a |

Explanations were tested in `after-the-freeze.py` (not scored): interpolation-based `qgmm1d` plus no abs matches the authors' output on all 8 cases (including nan). The frozen score stays 1 of 8.

Ledger items to fix: C-WDL-DWASSERSTEIN_FORMULA (add the `q` argument, the interpolation-based quantile, and that there is no abs, so only even p is valid); add a new CODE_FACT for `qgmm1d` (lib/WDL.py:14-23). C-THM-INTERPOL_MONOTONIC mentions interpolation but concerns sparse quantiles, not this function, so it does not cover the gap.
