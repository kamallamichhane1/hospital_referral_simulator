"""Load trained forecasters. LightGBM is called through the raw Booster (about 8x faster
than the sklearn wrapper for the single-row calls the simulator makes)."""
import os
import pickle
import numpy as np
import lightgbm as lgb
from referral_sim_core import Config


class FastBooster:
    def __init__(self, booster):
        self.b = booster

    def predict_proba(self, X):
        q = float(self.b.predict(np.asarray(X, dtype=np.float64), num_threads=1)[0])
        return [[1.0 - q, q]]


def load_predictors(model_dir="./models", load=0.7, ref_share=None):
    """Load the model trained at a given offered load and referral share."""
    ref_share = Config().ref_share if ref_share is None else ref_share
    suf = f"_load{load:g}_ref{ref_share:g}"
    predictor_path = f"{model_dir}/predictors{suf}.pkl"
    booster_path = f"{model_dir}/lightgbm_occupancy{suf}.txt"
    if ref_share == 0.40 and not os.path.exists(predictor_path):
        legacy_suf = "" if load == 0.7 else f"_load{load:g}"
        predictor_path = f"{model_dir}/predictors{legacy_suf}.pkl"
        booster_path = f"{model_dir}/lightgbm_occupancy{legacy_suf}.txt"
    with open(predictor_path, "rb") as f:
        p = pickle.load(f)
    p.hgb = FastBooster(lgb.Booster(model_file=booster_path))
    p._memo = {}
    return p
