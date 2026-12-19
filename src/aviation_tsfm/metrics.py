import numpy as np


class Metrics:
    def __init__(self, horizon):
        self.n = 0
        self.absolute = np.zeros((horizon, 3), dtype=np.float64)
        self.squared = np.zeros((horizon, 3), dtype=np.float64)
        self.distance = np.zeros(horizon, dtype=np.float64)
        self.horizontal = np.zeros(horizon, dtype=np.float64)

    def update(self, prediction, target):
        if prediction.shape != target.shape or not np.isfinite(prediction).all() or not np.isfinite(target).all():
            raise ValueError('Prediction/target shape mismatch or nonfinite values')
        error = prediction.astype(np.float64) - target.astype(np.float64)
        self.n += len(error)
        self.absolute += np.abs(error).sum(axis=0)
        self.squared += np.square(error).sum(axis=0)
        self.distance += np.linalg.norm(error, axis=-1).sum(axis=0)
        self.horizontal += np.linalg.norm(error[:, :, :2], axis=-1).sum(axis=0)

    def result(self):
        if not self.n:
            raise ValueError('No evaluated windows')
        return {'windows': self.n, 'ade_m': float(self.distance.mean()/self.n),
                'fde_m': float(self.distance[-1]/self.n), 'horizontal_ade_m': float(self.horizontal.mean()/self.n),
                'axis_mae_m': (self.absolute.sum(axis=0)/(self.n*len(self.distance))).tolist(),
                'axis_rmse_m': np.sqrt(self.squared.sum(axis=0)/(self.n*len(self.distance))).tolist(),
                'horizon_ade_m': (self.distance/self.n).tolist(), 'horizon_axis_mae_m': (self.absolute/self.n).tolist()}
