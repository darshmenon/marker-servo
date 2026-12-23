"""Monte Carlo: how much pose error does corner pixel noise cause? Separates measurement noise from bias, so a height
error that stays when noise is zero is a bias (model, calibration), not noise."""
import cv2
import numpy as np

from .marker_pose import _square_corners


def pose_error_vs_noise(camera_matrix, rvec, tvec, size, noise_px, trials=200, seed=0):
    """Project the marker with the true pose, add Gaussian noise (px) to the corners, solve, and return
    dict(bias=[x,y,z] mean error in m, std=[x,y,z] std in m)."""
    rng = np.random.default_rng(seed)
    obj = _square_corners(size)
    c, _ = cv2.projectPoints(obj, np.asarray(rvec, float), np.asarray(tvec, float), camera_matrix, np.zeros(5))
    errs = []
    for _ in range(trials):
        noisy = c.reshape(4, 2) + rng.normal(0, noise_px, (4, 2))
        ok, r, t = cv2.solvePnP(obj, noisy, camera_matrix, np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if ok:
            errs.append(t.flatten() - np.asarray(tvec, float))
    e = np.array(errs)
    return dict(bias=e.mean(0).tolist(), std=e.std(0).tolist())
