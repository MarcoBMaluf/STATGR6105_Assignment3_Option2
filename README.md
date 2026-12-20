# STATGR6105 Assignment 3, Option II: testing a Ledger Lab transfer kit by reproducing a result

This repository holds my work for **Option II of Assignment 3 (STATGR6105)**. I used a **Ledger Lab transfer kit** (a structured "ledger" of a paper's claims, assumptions and code facts) for one paper, and ran the kit's `reproduce-a-result` skill with Claude to test whether the ledger is enough to rebuild part of the method.

**Headline result.** Claude rebuilt one function, `dWasserstein`, from the ledger alone and froze it before looking at the authors' code. **1 of 8** frozen test cases matched the authors' code. The ledger was **only partly enough**: it left out how the authors' quantile function is computed and that their formula has no absolute value. A shrunken run of the paper's Table 1 (ω = 0.1) landed within the agreed 10% of the paper's numbers, but that check barely depends on the rebuilt function (see [Limits](#limits)).

---

## Selected paper

**Wasserstein Distributional Learning via Majorization-Minimization**
Chengliang Tang, Nathan Lenssen, Ying Wei, Tian Zheng. *Proceedings of the 26th International Conference on Artificial Intelligence and Statistics (AISTATS) 2023*, PMLR 206.

- Paper PDF in this repo: `Assignment 3/tang23b.pdf` (29 pages)
- Authors' code: <https://github.com/TZstats-Columbia/WDL_MM_CTL>, **commit `b33034e`** (the commit the kit was built against, and the one used here)
- The method (WDL) fits a conditional Gaussian mixture whose parameters are predicted by boosted regression trees, trained with a majorization-minimization scheme on the 2-Wasserstein loss.

## Repository contents

```
STATGR6105_Assignment3_Option2/
├── README.md                        this file
└── Assignment 3/
    ├── tang23b.pdf                  the selected paper
    ├── Wasserstein Distributional Learning via Majorization-Minimization-transfer-kit.zip
    │                                the transfer kit as generated (includes the hidden .claude/skills folder)
    ├── transfer-kit/                the same kit, unzipped (see note below)
    ├── chat-export.md               full chat transcript, with every piece of code that was written or run
    ├── report.md                    one-page report (final conclusion)
    └── ledger-feedback.md           table of every miss, its cause, and the ledger ids to fix
```

**Inside `Assignment 3/transfer-kit/`** (all of it is data about the paper, produced by Ledger Lab):

| file | what it is |
|---|---|
| `START-HERE.md` | how to use the kit and its two skills |
| `method_digest.md` | the method, claims, assumptions and failure modes, each line tagged with a ledger id and status |
| `code-map.md` | what the authors' code does, by file and line range, with ledger ids |
| `transfer-card.md`, `reuse-checklist.md` | summaries for deciding whether the method fits a new problem |
| `ledger.yaml`, `ledger-v1.yaml` | the full ledger (49 claims, 15 assumptions) and its first version |
| `adversary-round1.json` | the adversarial reviewer's 17 challenges |
| `author-questions.md`, `stats.json`, `source.json` | open questions (none), build statistics, paper and code source |
| `checks/` | `lean_checks.py` and its results |

> **Note.** The unzipped `transfer-kit/` folder does **not** contain the hidden `.claude/` folder (the two skills and `blind_check.py`). Those are only inside the zip. To rerun, unzip the zip (see below).

**What is not in this repo as standalone files:** the code Claude wrote (`implementation.py`, `cases.py`, `reference.py`, `paper_check.py`, ...), the authors' code, and the simulation data. The Claude-written code is embedded in `chat-export.md` and can be extracted with the script below. The authors' code and data are cloned from their repository at commit `b33034e`.

## Prompts and answers

**Prompt sent to Claude** (with the kit zip attached):

```text
Unzip this, read START-HERE.md, and run the reproduce-a-result skill with me.
```

**Answers I gave to the skill's questions** (the skill asks one at a time):

| # | question | my answer |
|---|---|---|
| 1 | which function to rebuild? (options: `pred_boost`, `dWasserstein`, weight normalization) | `dWasserstein` |
| 2 | is there a paper number that depends on it? | yes (kept hidden until after the comparison) |
| 3 | may the authors' code be run in the sandbox? | yes |
| 4–5 | where is the number? | Table 1, page 6, row 1, column 1 (WDL, ω = 0.1, nested 5-fold cross validation) |
| 6 | tolerance for a match | within 10% (relative to the value from our run) |
| 7 | the paper's value | loss 0.05, R² 0.9 |

The skill's rules, in short: write the function from `method_digest.md`, `code-map.md` and `source.json` only; **freeze** it (a hash is stored, so it cannot be edited afterwards); only then fetch the authors' code and compare. Any gap filled from general knowledge goes into `gaps.md`.

## What was done

1. **Function rebuilt:** `dWasserstein(x, mu, sigma, pi, p=2)`, the p-th order Wasserstein distance between a sorted data vector and a Gaussian mixture. Quantiles come from a `qgmm1d` helper (bisection on the mixture CDF), levels `(i + 0.5) / n`, mean of `|q − x|^p`, raised to `1/p`.
2. **Frozen** with 8 test cases (`cases.py`): K = 1, 2, 3; p = 1, 2, 3; small n = 5; well-separated components; skewed weights. Tolerance `rtol = 1e-4`, `atol = 1e-6`.
3. **Compared** with the authors' `dWasserstein` in `lib/WDL.py` through a thin wrapper (`reference.py`) that only converts inputs and passes the quantile levels.
4. **Explained each miss** (`ledger-feedback.md`) and tested the explanations in an unscored copy (`after-the-freeze.py`).
5. **Table 1 check** (`paper_check.py`): the authors' nested 5-fold loop on their `setting_1` data (ω = 0.1), once with my frozen function swapped into the authors' module and once with the authors' own function.

## Results and evaluation evidence

### Frozen comparison: 1 of 8 cases match

| case | authors' value | rebuilt value | match |
|---|---|---|---|
| k1_single_gaussian_p2 | 0.147757 | 0.147757 | ✅ |
| k2_basic_p2 | 0.225009 | 0.224247 | ❌ |
| k2_separated_p2 | 3.162087 | 3.162890 | ❌ |
| k3_p2 | 0.303650 | 0.304112 | ❌ |
| k2_p1 | −0.047588 | 0.145589 | ❌ |
| k2_p3 | nan | 0.417536 | ❌ |
| n_small_5 | 1.087672 | 1.105906 | ❌ |
| skewed_weights_shifted | 0.755515 | 0.755413 | ❌ |

### Why it missed (details in `ledger-feedback.md`)

| cause | effect | likely ledger problem |
|---|---|---|
| Authors' `qgmm1d` builds a sorted grid of per-component quantiles and linearly interpolates (`np.interp`); it does not invert the CDF exactly | 0.03–1.7% differences (largest at n = 5) | missing from the ledger |
| Authors take no absolute value: `np.mean((ppf − x)**p) ** (1/p)` | p = 1 can be negative, p = 3 gives `nan`; valid only for even p | ledger unclear |
| Authors' function takes the quantile levels `q` as an argument | the digest lists only x, mu, sigma, pi | missing from the ledger |

An unscored copy (`after-the-freeze.py`) using the authors' interpolation approach and no absolute value reproduces the authors' output on **all 8 cases**, including the `nan`. The frozen score stays 1 of 8.

### Table 1 (WDL, ω = 0.1), nested 5-fold cross validation

| | test loss (MSE of quantile curves) | test R² |
|---|---|---|
| Paper, Table 1 (rounded) | 0.05 | 0.9 |
| This run, frozen `dWasserstein` swapped in | 0.055331 | 0.905799 |
| This run, authors' own `dWasserstein` | 0.055331 | 0.905799 |

Both paper values are within the agreed 10% (loss differs by 0.0053 against a limit of 0.0055; R² by 0.006 against 0.09).

### Conclusion and ledger items to fix

The ledger was **partly** enough for this function. Six gaps were filled from general knowledge (`gaps.md`), and two of them changed results. To fix:

- `C-WDL-DWASSERSTEIN_FORMULA`: add the `q` argument, say there is no absolute value (even p only), and that the result can be negative or `nan` for odd p.
- Add an item for `qgmm1d` (`lib/WDL.py` lines 14–23): sorted per-component quantile grid plus `np.interp`.
- `C-THM-INTERPOL_MONOTONIC` mentions interpolation but is about something else; it does not cover this gap.

## Limits

- One function, one attempt. Claude may have seen the paper or code in training, so "blind" means it did not open them, not that it had no prior knowledge.
- **The Table 1 check was shrunk** so it could run on a single CPU core inside the chat sandbox: K = 2 and learning rate 0.1 only (the authors search K ∈ {2, 3, 5}, lr ∈ {0.1, 0.01}), at most 100 boosting iterations (the authors use 300), and 50 bisection steps instead of 200 in the rebuilt `qgmm1d`. With one grid point and an iteration cap that was always reached, `dWasserstein` never changed what the fit did, which is why the rebuilt and authors' versions agree to six decimals. **This check is not sensitive to the rebuilt function.** A full-grid run would take hours.
- The paper's values are rounded (0.05, 0.9), the authors' notebook runs a single simulated dataset (seed 2022), and the digest mentions 500 Monte Carlo replications.
- The authors' notebook `Table_1_WDL.ipynb` defaults to `id_setting = 4` (ω = 1). `setting_k` uses `omega_list[k−1]`, so ω = 0.1 is `setting_1`, which is what was used.
- The ledger in the kit was written by small models and can be wrong; its one automated check crashed (`checks_crashed: 1` in `stats.json`).

## How to rerun

### Option A: repeat the Claude session (simplest)

1. In the Claude app (or claude.ai), turn on **code execution**.
2. Attach `Assignment 3/Wasserstein Distributional Learning via Majorization-Minimization-transfer-kit.zip` to a new chat.
3. Send: `Unzip this, read START-HERE.md, and run the reproduce-a-result skill with me.`
4. Answer the questions as in the table above. Results can differ a little from run to run, since Claude writes the function itself.

### Option B: Claude Code

Unzip the kit zip, open the `transfer-kit` folder in Claude Code, and type `/reproduce-a-result`.

### Option C: rerun the code from this repo without Claude

Requirements: Python 3 with `numpy`, `scipy`, `pandas`, `scikit-learn` (this run used scikit-learn 1.9.1), and `git`. No GPU. Approximate time: about 25 s per fold for the authors' version and about 90 s per fold for the rebuilt version (single core).

```bash
git clone https://github.com/MarcoBMaluf/STATGR6105_Assignment3_Option2.git
cd STATGR6105_Assignment3_Option2/"Assignment 3"
pip install numpy scipy pandas scikit-learn

# 1. unzip the kit: the zip contains the hidden .claude/skills folder that the repo's unzipped copy lacks
mkdir kit && cd kit
unzip "../Wasserstein Distributional Learning via Majorization-Minimization-transfer-kit.zip"
cd transfer-kit

# 2. get the Claude-written code out of the chat export
cat > extract_code.py <<'EOF'
import re, pathlib, sys
src = pathlib.Path(sys.argv[1]).read_text()
dest = pathlib.Path("my-reproduction/dWasserstein"); dest.mkdir(parents=True, exist_ok=True)
for name in ["plan.md", "gaps.md", "implementation.py", "cases.py", "reference.py", "paper_check.py"]:
    m = re.search(r"\*\*`" + re.escape(name) + r"`\*\*\n\n\x60{3}\w+\n(.*?)\n\x60{3}", src, re.S)
    (dest / name).write_text(m.group(1) + "\n"); print("wrote", dest / name)
EOF
python extract_code.py "../../chat-export.md"

# 3. fetch the authors' code at the commit used
git clone https://github.com/TZstats-Columbia/WDL_MM_CTL my-reproduction/authors-code
git -C my-reproduction/authors-code checkout b33034e

# 4. freeze, then compare (run from inside the function folder: reference.py uses relative paths)
cd my-reproduction/dWasserstein
python ../../.claude/skills/reproduce-a-result/scripts/blind_check.py freeze .
python ../../.claude/skills/reproduce-a-result/scripts/blind_check.py compare .
# expected last line: SCORE: 1 of 8 cases match the authors' code

# 5. Table 1 check (shrunken settings), one fold per call; repeat for MODE=authors
export KLIST=2 LRLIST=0.1 N_ITER=100 QITERS=50
for MODE in authors frozen; do
  for f in 0 1 2 3 4; do MODE=$MODE python paper_check.py $f; done
  MODE=$MODE python paper_check.py report
done
# expected: Test loss (MSE)=0.055331  Test R^2=0.905799 for both modes
```

Notes:

- `extract_code.py` copies the **final** `paper_check.py` (already patched for the shrunken run), so no extra patch step is needed. `after-the-freeze.py` (unscored explanation test) is also in `chat-export.md` but is not extracted by default.
- To attempt the paper's full setting, unset the environment variables (`unset KLIST LRLIST N_ITER QITERS`). Expect hours on one core, and run folds separately.
- The authors' simulation data is `data/simulation/setting_1/` inside their repo (200 distributions of 300 points each; generated by `codes/simulation/data_preparation.ipynb`, seed 2022, 5 folds). `paper_check.py` reads it from `my-reproduction/authors-code/`.

## Where to look first

- Short answer: `Assignment 3/report.md`
- Every miss and its cause: `Assignment 3/ledger-feedback.md`
- Everything that was said and run, in order: `Assignment 3/chat-export.md`
