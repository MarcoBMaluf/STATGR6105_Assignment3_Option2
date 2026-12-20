# Method digest: Wasserstein Distributional Learning via Majorization-Minimization

*uploaded PDF · code source/code/ @ `b33034e`*

Generated from the claim ledger. Every line ends with the ledger id it comes from and that item's status. Nothing here goes beyond the ledger.

## In brief

The WDL method learns a conditional distribution by fitting a Gaussian mixture model whose parameters are predicted by boosted regression trees. It optimises the 2‑Wasserstein loss via an EM‑style surrogate, guaranteeing monotonic loss decrease. This yields flexible, non‑linear conditional density estimates that respect monotonicity and mixture identifiability.

## How the method works

In the order the method runs.

- Each iteration of the WDL algorithm has computational complexity O(nKq^2 + nmd), where n is sample size, K components, q quantile levels, m dimension of covariates, and d tree depth. [C-DESIGN-COMPLEXITY_WDL, PROVEN]
- The Wasserstein distributional learning model is evaluated using a nested five‑fold cross‑validation scheme with hyper‑parameter selection for learning rate and number of iterations. [C-THM-WDL_CROSS_VALIDATION, SHOWN]
- The target loss L(θ) is guaranteed to decrease at each iteration of the optimization framework. [C-DESIGN-OPTIMIZATION_DECREASE, PROVEN]
- The surrogate function R(ν,θ) provides an upper bound on the original loss L(θ), i.e., L(θ) ≤ R(ν,θ). [C-DESIGN-SURROGATE_MAJORIZATION, PROVEN]
- The function pred_boost returns a weighted sum of the predictions of the models in model_list, weighted by the first n_term elements of lr_ for each sample in input_x. [C-WDL-PRED_BOOST_OUTPUT, CODE_FACT]
- The function dWasserstein computes the p‑th order Wasserstein distance between a sorted data vector x and a Gaussian mixture model specified by mu, sigma, pi, by first computing the mixture quantile function via qgmm1d and then taking the mean of the p‑th power of the difference between the quantiles and the data, raised to 1/p. [C-WDL-DWASSERSTEIN_FORMULA, CODE_FACT]
- When init='EM', the WDL function initializes the mixture parameters for each training sample by fitting a GaussianMixture model with K components to the sample’s distributional output Y_train[i] and sorting the resulting means, standard deviations, and log‑weights. [C-WDL-INIT_EM, CODE_FACT]
- The WDL fitting function returns a dictionary containing the best iteration index, lists of decision‑tree models for α, μ and σ, and the training and validation Wasserstein loss histories. [C-CODE-RETURN_STRUCTURE, CODE_FACT]
- Training stops early when the validation Wasserstein loss fails to improve for a number of iterations equal to the patience parameter; the best iteration is then selected as the one with minimal validation loss. [C-CODE-EARLY_STOPPING, CODE_FACT]
- Default hyper‑parameters are max_iter=300, max_depth=1, learning rate lr=0.1, loss criterion='absolute_error', early_stop=True, patience=5, and K=2 mixtures unless overridden by the caller. [C-CODE-DEFAULTS, CODE_FACT]
- The WDL implementation uses a learning rate of 0.1, warm‑up of 100 trees, and a default early‑stop patience of 10 iterations unless early_stop=False, in which case patience is set to max_iter. [C-DESIGN-WDL_DEFAULTS_CODE, CODE_FACT]
- The code normalizes the mixture weights by exponentiating the log‑weights and dividing by their row‑wise sum, ensuring that each sample’s component probabilities sum to one. [C-DESIGN-WDL_PI_NORMALIZATION_CODE, CODE_FACT]
- The training and validation losses are computed as the mean squared Wasserstein‑2 distance and negative log‑likelihood of the fitted 1‑D GMM, with a small epsilon added to avoid log‑zero. [C-DESIGN-WDL_LOSS_COMPUTATION_CODE, CODE_FACT]
- The WDL algorithm updates component means and standard deviations by fitting depth-1 decision trees (stumps) to the gradients of the Wasserstein loss with respect to log(sigma) and mu, using a learning rate 'lr'. [C-DESIGN-BOOSTING_STUMPS, CODE_FACT]
- The optimal standard deviation for each component is computed as the square root of the weighted variance of the response variable Y, plus a small epsilon to prevent division by zero or explosion. [C-COMPUTATIONAL-GRADIENT_FORMULA, CODE_FACT]
- To enforce the order constraint for identifiability, the code sorts the optimal means and reorders the corresponding mixture weights accordingly. [C-DESIGN-IDENTIFIABILITY-CODE, CODE_FACT]

## Theory

- The WDL framework satisfies a universal approximation property: for any target conditional distribution in ∈ ∈ ∈, there exists a mapping ∈ ∈ ∈ such that the Wasserstein distance between the target and the model output can be made arbitrarily small. (under the assumption that the semi‑parametric family is sufficiently rich) [C-THM-UNIVERSAL_APPROX, PROVEN]
- The SCGMM estimator is uniformly consistent in estimating the true conditional distribution under Assumptions 3 and 4. (Requires the minimizer to be unique up to equivalence and estimators to lie in a compact set.) [C-THM-CONSISTENCY, PROVEN]
- For any two continuous PDFs f and g with mixture decompositions f=∑kπkfk and g=∑kπk gk, the Wasserstein loss W2^2(f,g) is upper bounded by the integral ∫(G−1∘Fθ(t)−t)Fk(t)dt, providing a tight majorization. (none) [C-THM-MM_MAJORIZATION, PROVEN]
- The optimal mixture weights πk minimizing the target loss L(θ)=W2^2(fθ,fD) can be obtained via the EM algorithm, yielding the update πk∝∫gk(x)fk(x)dx. (none) [C-THM-EM_PI_OPTIMIZATION, PROVEN]
- In the simulation settings reported (Gaussian mixture model with noise levels 0.1, 0.2, 0.5, 1, 2), the proposed WDL framework accurately recovers the parameter functions τ(x) = {π(x), µ(x), σ²(x)}. [C-THM-WDL_RECOVERY, SHOWN]
- WDL achieves superior predictive performance compared to Frechet regression and CLR regression on functional outputs. [C-THM-WDL_PREDICTION, SHOWN]
- The family of finite Gaussian mixture distributions is dense in the space of probability measures with finite second moment under the 2-Wasserstein distance. (Requires finite second moment.) [C-THM-GAUSSIAN_MIXTURE_DENSITY, PROVEN]
- For compact support X, there exists a step function in the model class that approximates H uniformly within epsilon in W2 distance. (Applies specifically to compact sets X.) [C-THM-UNIVERSAL_APPROX_COMPACT, PROVEN]
- For any compact support X⊂ℝ^p and any ε>0, there exists a step‑function tree model τ(x) such that ∫_X W₂(H(x),f_τ(x)) dP_X(x) < ε. [C-THM-APPROX_WDL, PROVEN]
- Theorem 1 holds for any compact subset (Xsubsetmathbb{R}^p) by extending (H(x)) to the closure of (X) and using the continuity assumption. (generalization of Theorem 1) [C-THM-UNIVERSAL_APPROX_GENERAL, PROVEN]
- Linear interpolation of sparse quantiles into a dense array preserves the non‑crossing (monotonicity) constraint of the quantile function. [C-THM-INTERPOL_MONOTONIC, PROVEN]

## Results the method should reproduce

- The WDL framework achieves lower average Wasserstein loss than Fréchet regression and CLR regression across 500 Monte‑Carlo replications in the simulation study. [C-EMPIRICAL-WDL_EFFECTIVENESS, SHOWN]
- The Wasserstein distributional learning model achieves lower Wasserstein prediction loss and higher R²‑like statistics compared to baseline methods across the 500 Monte‑Carlo replicates. [C-THM-WDL_PERFORMANCE_METRICS, SHOWN]
- Wasserstein Distributional Learning (WDL) maintains lower Wasserstein loss than global Fréchet regression across noise levels ω=0.1, 0.3, 0.5, as shown in Table A2. [C-EMPIRICAL-WDL_NOISE_ROBUSTNESS, SHOWN]
- WDL is the only method that caps the plateau of cold days and achieves positive R‑squared within the 1925‑1975 window. [C-EMPIRICAL-WDL_PLATEAU_CAPABILITY, SHOWN]
- WDL accurately captures the nonlinear relationship between Gini, median income, and poverty rate in the test folds [C-EMPIRICAL-WDL_RELATIONSHIP_CAPTURE, SHOWN]
- WDL achieves lower Wasserstein loss than CLR on regional income distributions. [C-EMPIRICAL-WDL_PERFORMANCE_METRICS, SHOWN]
- The proposed WDL method preserves the true nonlinear association between covariates and response, outperforming linear baselines. [C-EMPIRICAL-WDL_NONLINEAR_PRESERVATION, SHOWN]
- WDL yields more convenient and accurate predictions for derived density summary statistics than competing methods. [C-EMPIRICAL-WDL_DENSITY_SUMMARY_ACCURACY, SHOWN]
- WDL avoids local optima that trap the vanilla EM algorithm, as evidenced by the screenshot in Figure A2 after 100 optimization steps. [C-EMPIRICAL-WDL_EM_STABILITY, SHOWN]
- In the linear simulation setup, the Wasserstein distributional learning framework achieves comparable performance to Fréchet regression and is robust to sparse quantile levels. [C-EMPIRICAL-WDL_LINEAR_SIM, SHOWN]
- Wasserstein distributional learning shows stable performance under different simulation settings. [C-EMPIRICAL-WDL_STABLE_PERFORMANCE, SHOWN]
- WDL can model daily temperature distribution using radiative forcing predictors and ENSO index, capturing quantile trends in climate data. [C-EMPIRICAL-WDL_CLIMATE_APPLICATION, SHOWN]
- WDL and Fréchet regression provide unbiased estimations of conditional quantiles, unlike CLR, due to their use of Wasserstein loss. (Based on visual inspection of ICE plots for the specific climate dataset.) [C-EMPIRICAL-WDL_UNBIASED_ICE, SHOWN]
- WDL performs better than Fréchet regression when there exists nonlinearity in the relationship between predictors and quantiles. (Observed in the context of solar radiation as a predictor.) [C-EMPIRICAL-WDL_NONLINEAR_SUPERIORITY, SHOWN]
- WDL accurately captures the shape of county-level income distributions, including variance and modal peaks. [C-EMPIRICAL-INCOME_EFFECTIVENESS, SHOWN]
- The functional partial dependence plots show that predicted conditional quantiles are monotonic increasing with each scalar input variable. [C-EMPIRICAL-PDP_MONOTONICITY, SHOWN]
- The partial dependence plots indicate that the model captures the relationship between input scalars and conditional quantiles across different data sources (CRM, DBT, EMP). [C-EMPIRICAL-PDP_RELATIONSHIP_CAPTURE, SHOWN]

## Requirements: assumptions you must respect

Explicit ones are stated by the paper; implicit ones are what the code or experiments rely on without saying so.

- Conditional density outcomes are non‑negative, Borel measurable, and integrate to one. [A-THM-PDF_PROPERTIES, explicit]
- The semi‑parametric conditional distribution family ∈ ∈ ∈ ∈ is sufficiently large and flexible so that the expected conditional distributions can be well approximated by its elements. Without it: [] [A-THM-SEMI_PARAM_FAMILY, explicit]
- The map from parameters θ to the distribution f_θ is continuous in the 2-Wasserstein distance. Without it: If the parameterization leads to discontinuous changes in the Wasserstein distance for small parameter changes, the consistency proof fails. [A-THM-CONTINUITY_PARAMS, explicit]
- Quantile functions of location‑scale families are linear in the location and scale parameters. [A-THM-QUANTILE_LINEARITY, explicit]
- The target distribution Fθ is a Gaussian mixture of the form fθ=∑kπkN(µk,σk). Without it: False [A-THM-GAUSSIAN_MIXTURE, explicit]
- The outputs of boosted regression trees (α_k(x) and z_k(x)) are real‑valued and can be exponentiated without numerical overflow. [A-DESIGN-REGTREE_OUTPUTS, explicit]
- The component means satisfy µ1(x)≤µ2(x) for all x∈X to avoid identifiability issues. [A-THM-GAUSSIAN_MIXTURE_MONOTONIC, explicit]
- The number of mixture components in the Wasserstein distributional learning model is fixed to three, corresponding to low, medium, and high temperature regimes. [A-THM-MIXTURE_COMPONENTS, explicit]
- Fréchet regression relies on a linear model assumption for the relationship between covariates and quantile functions. [A-THM-FRECHET_LINEAR_ASSUMPTION, implicit]
- Income data are log‑transformed before modeling Without it: [] [A-THM-LOG_TRANSFORM, explicit]
- The mapping H is L-Lipschitz continuous with respect to the 2-Wasserstein distance. Without it: If H is not Lipschitz continuous, the uniform approximation argument in Step 1 fails. [A-THM-LIPSCHITZ_CONTINUITY, implicit]
- The data distribution PX has light tails so that ∫_{S}‖x−x0‖² dPX(x) can be made arbitrarily small by choosing a large enough compact set S. Without it: [] [A-THM-LIGHT_TAIL_PX, implicit]
- The mapping (H(x)) is continuous on the closure of (X) and can be extended to (X) via limits of points in (X). Without it: [] [A-THM-CONTINUITY_GENERAL, implicit]
- The observed seasonal temperature patterns (higher spring/autumn, lower summer variability) are caused by averaging records from multiple weather stations in both the north and south hemispheres. Without it: If the pattern persists with single-hemisphere data, the explanation is invalid. [A-EMPIRICAL-HEMISPHERE_AVERAGING, explicit]
- WDL assumes training data are i.i.d. samples from the target distribution. [A-THM-WDL_DATA_HYPOTHESIS, explicit]

## Where it fails

- If the minimizer is not unique (violates Assumption 4) [C-THM-CONSISTENCY]
- If the parameter map is not continuous (violates Assumption 3) [C-THM-CONSISTENCY]
- If the target distribution does not have a finite second moment. [C-THM-GAUSSIAN_MIXTURE_DENSITY]
- If X is not compact or H is not Lipschitz continuous. [C-THM-UNIVERSAL_APPROX_COMPACT]
- If the nonlinearity is too complex for the model capacity to capture unbiasedly. [C-EMPIRICAL-WDL_UNBIASED_ICE]
- If the relationship is purely linear, where Fréchet regression may be comparable or more efficient. [C-EMPIRICAL-WDL_NONLINEAR_SUPERIORITY]

## Not established: do not rely on these

The paper says these, but a check failed, a challenge stands, or there is no support.

- We present an efficient Majorization‑Minimization optimization algorithm, Wasserstein Distributional Learning (WDL). [C-DESIGN-WDL_ALGORITHM, ASSERTED]
- An order constraint on component means (µ1(x) ≤ ... ≤ µK(x)) is added to ensure model identifiability. [C-DESIGN-IDENTIFIABILITY, ASSERTED]
- The surrogate loss used in the majorization‑minimization algorithm lower‑bounds the original Wasserstein objective. [C-THM-SURROGATE_LOWER_BOUND, ASSERTED]
- Integrating the WDL algorithm with boosting enables distributional learning between G and X in the product space F⊗T. [C-DESIGN-BOOSTING_INTEGRATION, ASSERTED]
- Functional partial dependence plots show how each method interprets the relationship between predicted density and scalar covariates. [C-EMPIRICAL-INCOME_DEPENDENCE_PLOT, ASSERTED]
