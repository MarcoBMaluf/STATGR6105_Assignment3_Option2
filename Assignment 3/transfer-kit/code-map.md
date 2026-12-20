# Code map: Wasserstein Distributional Learning via Majorization-Minimization

What the authors' code does, by file, as recorded in the ledger. Commit: b33034e.

## lib/WDL.py

| lines | what the code does | id |
|---|---|---|
| 26-37 | The function dWasserstein computes the p‑th order Wasserstein distance between a sorted data vector x and a Gaussian mixture model specified by mu, sigma, pi, by first computing the mixture quantile function via qgmm1d and then taking the mean of the p‑th power of the difference between the quantiles and the data, raised to 1/p. | `C-WDL-DWASSERSTEIN_FORMULA` |
| 40-48 | The function pred_boost returns a weighted sum of the predictions of the models in model_list, weighted by the first n_term elements of lr_ for each sample in input_x. | `C-WDL-PRED_BOOST_OUTPUT` |
| 97-107 | When init='EM', the WDL function initializes the mixture parameters for each training sample by fitting a GaussianMixture model with K components to the sample’s distributional output Y_train[i] and sorting the resulting means, standard deviations, and log‑weights. | `C-WDL-INIT_EM` |
| 233-242 | Training stops early when the validation Wasserstein loss fails to improve for a number of iterations equal to the patience parameter; the best iteration is then selected as the one with minimal validation loss. | `C-CODE-EARLY_STOPPING` |
| 250-254 | The WDL fitting function returns a dictionary containing the best iteration index, lists of decision‑tree models for α, μ and σ, and the training and validation Wasserstein loss histories. | `C-CODE-RETURN_STRUCTURE` |
| 259-261 | Default hyper‑parameters are max_iter=300, max_depth=1, learning rate lr=0.1, loss criterion='absolute_error', early_stop=True, patience=5, and K=2 mixtures unless overridden by the caller. | `C-CODE-DEFAULTS` |
| 270-282 | The WDL implementation uses a learning rate of 0.1, warm‑up of 100 trees, and a default early‑stop patience of 10 iterations unless early_stop=False, in which case patience is set to max_iter. | `C-DESIGN-WDL_DEFAULTS_CODE` |
| 347-351 | The code normalizes the mixture weights by exponentiating the log‑weights and dividing by their row‑wise sum, ensuring that each sample’s component probabilities sum to one. | `C-DESIGN-WDL_PI_NORMALIZATION_CODE` |
| 353-361 | The training and validation losses are computed as the mean squared Wasserstein‑2 distance and negative log‑likelihood of the fitted 1‑D GMM, with a small epsilon added to avoid log‑zero. | `C-DESIGN-WDL_LOSS_COMPUTATION_CODE` |
| 413 | The optimal standard deviation for each component is computed as the square root of the weighted variance of the response variable Y, plus a small epsilon to prevent division by zero or explosion. | `C-COMPUTATIONAL-GRADIENT_FORMULA` |
| 414-419 | To enforce the order constraint for identifiability, the code sorts the optimal means and reorders the corresponding mixture weights accordingly. **(differs from the paper)** | `C-DESIGN-IDENTIFIABILITY-CODE` |
| 425-435 | The WDL algorithm updates component means and standard deviations by fitting depth-1 decision trees (stumps) to the gradients of the Wasserstein loss with respect to log(sigma) and mu, using a learning rate 'lr'. | `C-DESIGN-BOOSTING_STUMPS` |

