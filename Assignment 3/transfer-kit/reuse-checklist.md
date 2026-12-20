# Before you reuse: Wasserstein Distributional Learning via Majorization-Minimization

Built from the verified claim ledger. Every line ends with the ledger id it comes from, so you can look up the quote, the code line or the check behind it.

## 1. Check that these assumptions hold for you

- [ ] Conditional density outcomes are non‑negative, Borel measurable, and integrate to one. *(explicit in the paper; no test exists; argue it from what you know about your domain)* `A-THM-PDF_PROPERTIES`
- [ ] The semi‑parametric conditional distribution family ∈ ∈ ∈ ∈ is sufficiently large and flexible so that the expected conditional distributions can be well approximated by its elements. *(explicit in the paper; check your setup or pipeline for it)* `A-THM-SEMI_PARAM_FAMILY`
- [ ] The map from parameters θ to the distribution f_θ is continuous in the 2-Wasserstein distance. *(explicit in the paper; check your setup or pipeline for it)* `A-THM-CONTINUITY_PARAMS`
- [ ] Quantile functions of location‑scale families are linear in the location and scale parameters. *(explicit in the paper; check your setup or pipeline for it)* `A-THM-QUANTILE_LINEARITY`
- [ ] The target distribution Fθ is a Gaussian mixture of the form fθ=∑kπkN(µk,σk). *(explicit in the paper; check it on your own data)* `A-THM-GAUSSIAN_MIXTURE`
- [ ] The outputs of boosted regression trees (α_k(x) and z_k(x)) are real‑valued and can be exponentiated without numerical overflow. *(explicit in the paper; no test exists; argue it from what you know about your domain)* `A-DESIGN-REGTREE_OUTPUTS`
- [ ] The component means satisfy µ1(x)≤µ2(x) for all x∈X to avoid identifiability issues. *(explicit in the paper; check your setup or pipeline for it)* `A-THM-GAUSSIAN_MIXTURE_MONOTONIC`
- [ ] The number of mixture components in the Wasserstein distributional learning model is fixed to three, corresponding to low, medium, and high temperature regimes. *(explicit in the paper; check your setup or pipeline for it)* `A-THM-MIXTURE_COMPONENTS`
- [ ] Fréchet regression relies on a linear model assumption for the relationship between covariates and quantile functions. *(implicit in the paper; no test exists; argue it from what you know about your domain)* `A-THM-FRECHET_LINEAR_ASSUMPTION`
- [ ] Income data are log‑transformed before modeling *(explicit in the paper; check your setup or pipeline for it)* `A-THM-LOG_TRANSFORM`
- [ ] The mapping H is L-Lipschitz continuous with respect to the 2-Wasserstein distance. *(implicit in the paper; no test exists; argue it from what you know about your domain)* `A-THM-LIPSCHITZ_CONTINUITY`
- [ ] The data distribution PX has light tails so that ∫_{S}‖x−x0‖² dPX(x) can be made arbitrarily small by choosing a large enough compact set S. *(implicit in the paper; no test exists; argue it from what you know about your domain)* `A-THM-LIGHT_TAIL_PX`
- [ ] The mapping (H(x)) is continuous on the closure of (X) and can be extended to (X) via limits of points in (X). *(implicit in the paper; check your setup or pipeline for it)* `A-THM-CONTINUITY_GENERAL`
- [ ] The observed seasonal temperature patterns (higher spring/autumn, lower summer variability) are caused by averaging records from multiple weather stations in both the north and south hemispheres. *(explicit in the paper; no test exists; argue it from what you know about your domain)* `A-EMPIRICAL-HEMISPHERE_AVERAGING`
- [ ] WDL assumes training data are i.i.d. samples from the target distribution. *(explicit in the paper; check it on your own data)* `A-THM-WDL_DATA_HYPOTHESIS`

## 2. Go / no-go gate

- [ ] check that training data are i.i.d. from target distribution [A-THM-WDL_DATA_HYPOTHESIS]
- [ ] ensure K is fixed and consistent across samples [A-THM-MIXTURE_COMPONENTS]
- [ ] verify initial EM fit converges to a valid Gaussian mixture [C-WDL-INIT_EM]
- [ ] confirm quantile interpolation preserves monotonicity [C-THM-INTERPOL_MONOTONIC]

## 3. What you must have

- [ ] i.i.d. training samples (x_i,t_i) with t_i∈ℝ^p
- [ ] fixed number of mixture components K (typically 3)
- [ ] initialisation scheme (e.g., EM)
- [ ] quantile levels for tree outputs

## 4. What you can rely on

Established by a proof, the paper's own experiment, a passing check, or the code itself.

- **PROVEN** The WDL framework satisfies a universal approximation property: for any target conditional distribution in ∈ ∈ ∈, there exists a mapping ∈ ∈ ∈ such that the Wasserstein distance between the target and the model output can be made arbitrarily small. `C-THM-UNIVERSAL_APPROX`
- **PROVEN** The SCGMM estimator is uniformly consistent in estimating the true conditional distribution under Assumptions 3 and 4. `C-THM-CONSISTENCY`
- **PROVEN** For any two continuous PDFs f and g with mixture decompositions f=∑kπkfk and g=∑kπk gk, the Wasserstein loss W2^2(f,g) is upper bounded by the integral ∫(G−1∘Fθ(t)−t)Fk(t)dt, providing a tight majorization. `C-THM-MM_MAJORIZATION`
- **PROVEN** The optimal mixture weights πk minimizing the target loss L(θ)=W2^2(fθ,fD) can be obtained via the EM algorithm, yielding the update πk∝∫gk(x)fk(x)dx. `C-THM-EM_PI_OPTIMIZATION`
- **PROVEN** Each iteration of the WDL algorithm has computational complexity O(nKq^2 + nmd), where n is sample size, K components, q quantile levels, m dimension of covariates, and d tree depth. `C-DESIGN-COMPLEXITY_WDL`
- **PROVEN** The family of finite Gaussian mixture distributions is dense in the space of probability measures with finite second moment under the 2-Wasserstein distance. `C-THM-GAUSSIAN_MIXTURE_DENSITY`
- **PROVEN** For compact support X, there exists a step function in the model class that approximates H uniformly within epsilon in W2 distance. `C-THM-UNIVERSAL_APPROX_COMPACT`
- **PROVEN** For any compact support X⊂ℝ^p and any ε>0, there exists a step‑function tree model τ(x) such that ∫_X W₂(H(x),f_τ(x)) dP_X(x) < ε. `C-THM-APPROX_WDL`
- **PROVEN** Theorem 1 holds for any compact subset (Xsubsetmathbb{R}^p) by extending (H(x)) to the closure of (X) and using the continuity assumption. `C-THM-UNIVERSAL_APPROX_GENERAL`
- **PROVEN** The target loss L(θ) is guaranteed to decrease at each iteration of the optimization framework. `C-DESIGN-OPTIMIZATION_DECREASE`
- **PROVEN** The surrogate function R(ν,θ) provides an upper bound on the original loss L(θ), i.e., L(θ) ≤ R(ν,θ). `C-DESIGN-SURROGATE_MAJORIZATION`
- **PROVEN** Linear interpolation of sparse quantiles into a dense array preserves the non‑crossing (monotonicity) constraint of the quantile function. `C-THM-INTERPOL_MONOTONIC`
- **SHOWN** The WDL framework achieves lower average Wasserstein loss than Fréchet regression and CLR regression across 500 Monte‑Carlo replications in the simulation study. `C-EMPIRICAL-WDL_EFFECTIVENESS`
- **SHOWN** WDL achieves superior predictive performance compared to Frechet regression and CLR regression on functional outputs. `C-THM-WDL_PREDICTION`
- **SHOWN** The Wasserstein distributional learning model achieves lower Wasserstein prediction loss and higher R²‑like statistics compared to baseline methods across the 500 Monte‑Carlo replicates. `C-THM-WDL_PERFORMANCE_METRICS`
- …and 18 more in the ledger.

## 5. Treat with care

Stated without support, contested, or weakened by a challenge.

- **ASSERTED** We present an efficient Majorization‑Minimization optimization algorithm, Wasserstein Distributional Learning (WDL). `C-DESIGN-WDL_ALGORITHM`
- **ASSERTED** An order constraint on component means (µ1(x) ≤ ... ≤ µK(x)) is added to ensure model identifiability. *(open: No proof or empirical evidence is provided in the paper or code; the claim remains asserted without support.)* `C-DESIGN-IDENTIFIABILITY`
- **ASSERTED** The surrogate loss used in the majorization‑minimization algorithm lower‑bounds the original Wasserstein objective. *(open: The paper provides no derivation or empirical validation; the claim stays asserted.)* `C-THM-SURROGATE_LOWER_BOUND`
- **ASSERTED** Integrating the WDL algorithm with boosting enables distributional learning between G and X in the product space F⊗T. *(open: No supporting proof, figure, or experiment is present; the claim remains unsupported.)* `C-DESIGN-BOOSTING_INTEGRATION`
- **SHOWN** In the simulation settings reported (Gaussian mixture model with noise levels 0.1, 0.2, 0.5, 1, 2), the proposed WDL framework accurately recovers the parameter functions τ(x) = {π(x), µ(x), σ²(x)}. *(claim narrowed: The claim is narrowed to the specific simulation settings reported in the paper.)* `C-THM-WDL_RECOVERY`
- **SHOWN** The Wasserstein distributional learning model is evaluated using a nested five‑fold cross‑validation scheme with hyper‑parameter selection for learning rate and number of iterations. *(claim narrowed: Only the single split shown in Figure 3 provides evidence; the nested five‑fold scheme is not demonstrated in the excerpt.)* `C-THM-WDL_CROSS_VALIDATION`
- **SHOWN** Wasserstein Distributional Learning (WDL) maintains lower Wasserstein loss than global Fréchet regression across noise levels ω=0.1, 0.3, 0.5, as shown in Table A2. *(claim narrowed: Evidence only shows WDL losses; comparison to Fréchet regression is missing.)* `C-EMPIRICAL-WDL_NOISE_ROBUSTNESS`
- **SHOWN** The proposed WDL method preserves the true nonlinear association between covariates and response, outperforming linear baselines. *(claim narrowed: Only qualitative statement present; quantitative comparison missing.)* `C-EMPIRICAL-WDL_NONLINEAR_PRESERVATION`
- **SHOWN** WDL yields more convenient and accurate predictions for derived density summary statistics than competing methods. *(claim narrowed: Figure 5 shows qualitative comparison; no quantitative accuracy metrics provided.)* `C-EMPIRICAL-WDL_DENSITY_SUMMARY_ACCURACY`
- **SHOWN** WDL and Fréchet regression provide unbiased estimations of conditional quantiles, unlike CLR, due to their use of Wasserstein loss. *(open: Insufficient empirical evidence; claim remains SHOWN with noted limitation.)* `C-EMPIRICAL-WDL_UNBIASED_ICE`
- **ASSERTED** Functional partial dependence plots show how each method interprets the relationship between predicted density and scalar covariates. `C-EMPIRICAL-INCOME_DEPENDENCE_PLOT`
- **SHOWN** The functional partial dependence plots show that predicted conditional quantiles are monotonic increasing with each scalar input variable. *(open: not settled in this round)* `C-EMPIRICAL-PDP_MONOTONICITY`
- **SHOWN** The partial dependence plots indicate that the model captures the relationship between input scalars and conditional quantiles across different data sources (CRM, DBT, EMP). *(claim narrowed: The paper text explicitly states 'Since there is no ground truth in the real dataset, this figure only explains how each method interprets t)* `C-EMPIRICAL-PDP_RELATIONSHIP_CAPTURE`
- **CODE_FACT** The code normalizes the mixture weights by exponentiating the log‑weights and dividing by their row‑wise sum, ensuring that each sample’s component probabilities sum to one. *(open: not settled in this round)* `C-DESIGN-WDL_PI_NORMALIZATION_CODE`
- **CODE_FACT** The optimal standard deviation for each component is computed as the square root of the weighted variance of the response variable Y, plus a small epsilon to prevent division by zero or explosion. *(open: not settled in this round)* `C-COMPUTATIONAL-GRADIENT_FORMULA`
- **CODE_FACT** To enforce the order constraint for identifiability, the code sorts the optimal means and reorders the corresponding mixture weights accordingly. *(claim narrowed: The code reorders only the mixture weights; gradients are not reordered as claimed.)* `C-DESIGN-IDENTIFIABILITY-CODE`

## 6. Where the code differs from the paper

- To enforce the order constraint for identifiability, the code sorts the optimal means and reorders the corresponding mixture weights accordingly. `C-DESIGN-IDENTIFIABILITY-CODE`

## 8. After you run it

- [ ] compute Wasserstein loss on a held‑out validation set and compare to baseline methods
- [ ] plot predicted vs. empirical quantile functions to check monotonicity
- [ ] inspect EM convergence diagnostics (log‑likelihood trace)
- [ ] verify component means ordering after training
