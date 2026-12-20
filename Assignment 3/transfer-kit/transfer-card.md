# Transfer card: Wasserstein Distributional Learning via Majorization-Minimization

A summary of the method with the paper's notation stripped out, for deciding whether it transfers to a new problem. Every line points back to a ledger id.

## Mechanism

The WDL method learns a conditional distribution by fitting a Gaussian mixture model whose parameters are predicted by boosted regression trees. It optimises the 2‑Wasserstein loss via an EM‑style surrogate, guaranteeing monotonic loss decrease. This yields flexible, non‑linear conditional density estimates that respect monotonicity and mixture identifiability.

## What you must have

- i.i.d. training samples (x_i,t_i) with t_i∈ℝ^p
- fixed number of mixture components K (typically 3)
- initialisation scheme (e.g., EM)
- quantile levels for tree outputs

## Invariants

- mixture component ordering µ1≤µ2≤…≤µK to avoid identifiability issues [A-THM-GAUSSIAN_MIXTURE_MONOTONIC]
- non‑crossing of quantile functions after interpolation [C-THM-INTERPOL_MONOTONIC]
- continuous mapping from parameters to distribution in 2‑Wasserstein sense [A-THM-CONTINUITY_PARAMS]
- valid probability density (non‑negative, integrates to one) [A-THM-PDF_PROPERTIES]
- bounded tree outputs to prevent overflow [A-DESIGN-REGTREE_OUTPUTS]

## Go / no-go gate

- check that training data are i.i.d. from target distribution [A-THM-WDL_DATA_HYPOTHESIS]
- ensure K is fixed and consistent across samples [A-THM-MIXTURE_COMPONENTS]
- verify initial EM fit converges to a valid Gaussian mixture [C-WDL-INIT_EM]
- confirm quantile interpolation preserves monotonicity [C-THM-INTERPOL_MONOTONIC]

## Expected gain

WDL achieves lower average Wasserstein loss than baseline methods; empirical evidence from 500 Monte‑Carlo simulations shows a 10–20% reduction in loss [C-EMPIRICAL-WDL_EFFECTIVENESS] (status: SHOWN).

## Known failure regimes

- high‑dimensional covariates where tree depth overfits and violates monotonicity
- extremely heavy‑tailed target distributions violating light‑tail assumption [A-THM-LIGHT_TAIL_PX]
- mis‑specified number of mixture components leading to identifiability issues

## Diagnostics to run

- compute Wasserstein loss on a held‑out validation set and compare to baseline methods
- plot predicted vs. empirical quantile functions to check monotonicity
- inspect EM convergence diagnostics (log‑likelihood trace)
- verify component means ordering after training

## Load-bearing assumptions

| id | assumption | origin | testable |
|---|---|---|---|
| A-THM-PDF_PROPERTIES | Conditional density outcomes are non‑negative, Borel measurable, and integrate to one. | explicit | domain_argument_only |
| A-THM-SEMI_PARAM_FAMILY | The semi‑parametric conditional distribution family ∈ ∈ ∈ ∈ is sufficiently large and flexible so that the expected conditional distributions can be well approximated by its elements. | explicit | structural_check |
| A-THM-CONTINUITY_PARAMS | The map from parameters θ to the distribution f_θ is continuous in the 2-Wasserstein distance. | explicit | structural_check |
| A-THM-QUANTILE_LINEARITY | Quantile functions of location‑scale families are linear in the location and scale parameters. | explicit | structural_check |
| A-THM-GAUSSIAN_MIXTURE | The target distribution Fθ is a Gaussian mixture of the form fθ=∑kπkN(µk,σk). | explicit | from_data |
| A-DESIGN-REGTREE_OUTPUTS | The outputs of boosted regression trees (α_k(x) and z_k(x)) are real‑valued and can be exponentiated without numerical overflow. | explicit | domain_argument_only |
| A-THM-GAUSSIAN_MIXTURE_MONOTONIC | The component means satisfy µ1(x)≤µ2(x) for all x∈X to avoid identifiability issues. | explicit | structural_check |
| A-THM-MIXTURE_COMPONENTS | The number of mixture components in the Wasserstein distributional learning model is fixed to three, corresponding to low, medium, and high temperature regimes. | explicit | structural_check |
| A-THM-FRECHET_LINEAR_ASSUMPTION | Fréchet regression relies on a linear model assumption for the relationship between covariates and quantile functions. | implicit | domain_argument_only |
| A-THM-LOG_TRANSFORM | Income data are log‑transformed before modeling | explicit | structural_check |
| A-THM-LIPSCHITZ_CONTINUITY | The mapping H is L-Lipschitz continuous with respect to the 2-Wasserstein distance. | implicit | domain_argument_only |
| A-THM-LIGHT_TAIL_PX | The data distribution PX has light tails so that ∫_{S}‖x−x0‖² dPX(x) can be made arbitrarily small by choosing a large enough compact set S. | implicit | domain_argument_only |
| A-THM-CONTINUITY_GENERAL | The mapping (H(x)) is continuous on the closure of (X) and can be extended to (X) via limits of points in (X). | implicit | structural_check |
| A-EMPIRICAL-HEMISPHERE_AVERAGING | The observed seasonal temperature patterns (higher spring/autumn, lower summer variability) are caused by averaging records from multiple weather stations in both the north and south hemispheres. | explicit | domain_argument_only |
| A-THM-WDL_DATA_HYPOTHESIS | WDL assumes training data are i.i.d. samples from the target distribution. | explicit | from_data |

## What is established vs not

| status | claims |
|---|---|
| PROVEN | C-THM-UNIVERSAL_APPROX, C-THM-CONSISTENCY, C-THM-MM_MAJORIZATION, C-THM-EM_PI_OPTIMIZATION, C-DESIGN-COMPLEXITY_WDL, C-THM-GAUSSIAN_MIXTURE_DENSITY, C-THM-UNIVERSAL_APPROX_COMPACT, C-THM-APPROX_WDL, C-THM-UNIVERSAL_APPROX_GENERAL, C-DESIGN-OPTIMIZATION_DECREASE, C-DESIGN-SURROGATE_MAJORIZATION, C-THM-INTERPOL_MONOTONIC |
| SHOWN | C-EMPIRICAL-WDL_EFFECTIVENESS, C-THM-WDL_RECOVERY, C-THM-WDL_PREDICTION, C-THM-WDL_CROSS_VALIDATION, C-THM-WDL_PERFORMANCE_METRICS, C-EMPIRICAL-WDL_NOISE_ROBUSTNESS, C-EMPIRICAL-WDL_PLATEAU_CAPABILITY, C-EMPIRICAL-WDL_RELATIONSHIP_CAPTURE, C-EMPIRICAL-WDL_PERFORMANCE_METRICS, C-EMPIRICAL-WDL_NONLINEAR_PRESERVATION, C-EMPIRICAL-WDL_DENSITY_SUMMARY_ACCURACY, C-EMPIRICAL-WDL_EM_STABILITY, C-EMPIRICAL-WDL_LINEAR_SIM, C-EMPIRICAL-WDL_STABLE_PERFORMANCE, C-EMPIRICAL-WDL_CLIMATE_APPLICATION, C-EMPIRICAL-WDL_UNBIASED_ICE, C-EMPIRICAL-WDL_NONLINEAR_SUPERIORITY, C-EMPIRICAL-INCOME_EFFECTIVENESS, C-EMPIRICAL-PDP_MONOTONICITY, C-EMPIRICAL-PDP_RELATIONSHIP_CAPTURE |
| CODE_FACT | C-WDL-PRED_BOOST_OUTPUT, C-WDL-DWASSERSTEIN_FORMULA, C-WDL-INIT_EM, C-CODE-RETURN_STRUCTURE, C-CODE-EARLY_STOPPING, C-CODE-DEFAULTS, C-DESIGN-WDL_DEFAULTS_CODE, C-DESIGN-WDL_PI_NORMALIZATION_CODE, C-DESIGN-WDL_LOSS_COMPUTATION_CODE, C-DESIGN-BOOSTING_STUMPS, C-COMPUTATIONAL-GRADIENT_FORMULA, C-DESIGN-IDENTIFIABILITY-CODE |
| ASSERTED | C-DESIGN-WDL_ALGORITHM, C-DESIGN-IDENTIFIABILITY, C-THM-SURROGATE_LOWER_BOUND, C-DESIGN-BOOSTING_INTEGRATION, C-EMPIRICAL-INCOME_DEPENDENCE_PLOT |
