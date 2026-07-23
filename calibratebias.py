""""
Empirical bias correction, calibrated against labeled dataset Google MST-E.

"""

import json
from typing import List, Dict, Optional

import numpy as np
from sklearn.isotonic import IsotonicRegression

class BiasCalibrator:
    def __init__(self):
        self.x_thresholds: Optional[np.ndarray] = None
        self.y_thresholds: Optional[np.ndarray] = None
        self.n_samples_fit = 0

    def fit(self, predicted_indices: List[int], true_indices: List[int]):
        predicted_indices = np.asarray(predicted_indices, dtype = float)
        true_indices =  np.asarray(true_indices, dtype = float)
        assert len(predicted_indices) == len(true_indices)
        assert len(predicted_indices) >= 10, (
            #reasonable no. of samples required to fit meaningful correction curve   
        )
        iso = IsotonicRegression(y_min=1, y_max=10, out_of_bounds="clip", increasing=True)
        iso.fit(predicted_indices, true_indices)
 
        # Only the breakpoints are saved/used going forward -- these fully
        # describe the fitted piecewise-linear isotonic curve.
        self.x_thresholds = np.asarray(iso.X_thresholds_, dtype=float)
        self.y_thresholds = np.asarray(iso.y_thresholds_, dtype=float)
        self.n_samples_fit = len(predicted_indices)
        return self
    
    def apply(self, predicted_index: int) -> int:
        if self.x_thresholds is None:
            raise RuntimeError("Calibrator not fitted/loaded yet.")
        corrected = np.interp(float(predicted_index), self.x_thresholds, self.y_thresholds)
        return int(round(np.clip(corrected, 1, 10)))
    
    def report(self, predicted_indices: List[int], true_indices: List[int]) -> Dict:
        """Quick before/after accuracy check on a held-out set."""
        preds = np.asarray(predicted_indices, dtype = float)
        trues = np.asarray(true_indices, dtype = float)
        raw_acc = float(np.mean(preds == trues))
        raw_within1 = float(np.mean(np.abs(preds - trues) <= 1))
 
        corrected = np.array([self.apply(p) for p in preds])
        corr_acc = float(np.mean(corrected == trues))
        corr_within1 = float(np.mean(np.abs(corrected - trues) <= 1))
 
        return {
            "n": len(preds),
            "raw_exact_accuracy": raw_acc,
            "raw_within1_accuracy": raw_within1,
            "calibrated_exact_accuracy": corr_acc,
            "calibrated_within1_accuracy": corr_within1,
        }
    
    def save(self, path:str):
        if self._iso is None:
            raise RuntimeError("Nothing fitted yet.")
        
        data = {
            "x_thresholds": self._iso.X_thresholds_.tolist(),
            "y_thresholds": self._iso.y_thresholds_.tolist(),
            "n_samples_fit": self.n_samples_fit
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path:str)->"BiasCalibrator":
        with open(path) as f:
            data = json.load(f)
        obj = cls()
        obj.x_thresholds = np.array(data["x_thresholds"], dtype=float)
        obj.y_thresholds = np.array(data["y_thresholds"], dtype=float)
        obj.n_samples_fit = data["n_samples_fit"]
        return obj  

if __name__ == "__main__":
    # Minimal smoke test with synthetic 'compressed toward the middle'
    # predictions, to confirm the correction curve does what it should.
    rng = np.random.default_rng(0)
    true = rng.integers(1, 11, size=200)
    # simulate compression: predicted = 5.5 + 0.55*(true - 5.5) + noise
    predicted = np.clip(
        np.round(5.5 + 0.55 * (true - 5.5) + rng.normal(0, 0.4, size=200)), 1, 10
    ).astype(int)
 
    cal = BiasCalibrator().fit(predicted.tolist(), true.tolist())
    print("Before save/load:", cal.report(predicted.tolist(), true.tolist()))
 
    cal.save("_smoketest_calibration.json")
    cal2 = BiasCalibrator.load("_smoketest_calibration.json")  # fresh object, load-only
    print("After save/load: ", cal2.report(predicted.tolist(), true.tolist()))
 
    # Confirm loaded calibrator matches the original exactly on a single value
    test_val = 3
    assert cal.apply(test_val) == cal2.apply(test_val), "Mismatch after save/load!"
    print(f"apply({test_val}) matches before/after save+load: {cal2.apply(test_val)}")    