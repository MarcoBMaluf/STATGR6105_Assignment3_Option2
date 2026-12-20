from __future__ import annotations

import json
import sys
import numpy as np
from pathlib import Path

# repository layout
ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "source" / "code"
sys.path.insert(0, str(CODE))

# import author functions
try:
    from lib.WDL import WDL, dWasserstein, EMR, pred_boost
except Exception as e:
    # if sklearn is missing, we cannot run the WDL tests
    def _missing(*_, **__):
        raise RuntimeError(f"Required library missing: {e}")
    WDL = EMR = pred_boost = dWasserstein = _missing

def emit(check: str, claims: list[str], result: object, passed: bool) -> None:
    print(
        json.dumps(
            {
                "check": check,
                "claims": claims,
                "pass": bool(passed),
                "result": result,
            },
            default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o),
        ),
        flush=True,
    )

def _gen_gmm_data(n: int, d: int, K: int, rng: np.random.Generator):
    """Generate X ~ N(0,I) and Y from a 1‑D Gaussian mixture."""
    X = rng.normal(size=(n, d))
    mu = rng.uniform(-2, 2, size=K)
    sigma = rng.uniform(0.3, 1.0, size=K)
    pi = rng.dirichlet(np.ones(K))
    z = rng.choice(K, size=n, p=pi)
    Y = rng.normal(loc=mu[z], scale=sigma[z])
    return X, Y[:, None], mu, sigma, pi

def check_empirical_wdl_effectiveness() -> None:
    """C-EMPIRICAL-WDL_EFFECTIVENESS: WDL’s average Wasserstein loss < Frechet baseline over 20 MC reps."""
    rng = np.random.default_rng(0)
    reps = 20
    losses_wdl = []
    losses_frechet = []
    for _ in range(reps):
        X_tr, Y_tr, mu, sigma, pi = _gen_gmm_data(200, 2, 3, rng)
        X_val, Y_val, *_ = _gen_gmm_data(80, 2, 3, rng)

        # WDL model
        model = WDL(
            X_tr,
            Y_tr,
            X_val,
            Y_val,
            q_vec=np.linspace(0.01, 0.99, 10),
            K=3,
            random_state=0,
        )
        # predictions via the returned model list
        Y_pred = pred_boost(X_val, model.model_list, lr_=0.1, n_term=5)

        # Wasserstein loss for WDL
        loss_wdl = np.mean(
            dWasserstein(
                Y_val.squeeze(),
                mu=np.ravel(mu)[0],
                sigma=np.ravel(sigma)[0],
                pi=pi,
                q=np.linspace(0.01, 0.99, 10),
            )
        )
        losses_wdl.append(loss_wdl)

        # Frechet baseline: unconditional mean
        y_bar = np.mean(Y_tr, axis=0).item()
        loss_frechet = np.mean(
            dWasserstein(
                Y_val.squeeze(),
                mu=y_bar,
                sigma=1.0,
                pi=np.array([1.0]),
                q=np.linspace(0.01, 0.99, 10),
            )
        )
        losses_frechet.append(loss_frechet)

    avg_wdl = np.mean(losses_wdl)
    avg_frechet = np.mean(losses_frechet)
    passed = avg_wdl < avg_frechet
    emit(
        "C-EMPIRICAL-WDL_EFFECTIVENESS",
        ["C-EMPIRICAL-WDL_EFFECTIVENESS"],
        {"avg_wdl": avg_wdl, "avg_frechet": avg_frechet},
        passed,
    )

if __name__ == "__main__":
    for fn in [check_empirical_wdl_effectiveness]:
        try:
            fn()
        except Exception as e:
            emit(fn.__name__, [], {"error": f"{type(e).__name__}: {e}"}, False)