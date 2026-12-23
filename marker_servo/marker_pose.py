"""ArUco marker pose from a camera image (OpenCV)."""
import cv2
import numpy as np


def _square_corners(size: float) -> np.ndarray:
    h = size / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float32)


def reprojection_error(obj, corners, rvec, tvec, camera_matrix, dist_coeffs) -> float:
    """RMS pixel distance between the detected corners and the pose's projection of the marker corners."""
    proj, _ = cv2.projectPoints(obj, rvec, tvec, camera_matrix, dist_coeffs)
    return float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - np.asarray(corners).reshape(4, 2)) ** 2, axis=1))))


def viewing_angle(rvec, tvec) -> float:
    """Angle (rad) between the marker normal and the line of sight; near 90 deg the pose is ill conditioned."""
    normal = cv2.Rodrigues(np.asarray(rvec, dtype=float))[0][:, 2]
    ray = -np.asarray(tvec, dtype=float).flatten()
    ray = ray / max(float(np.linalg.norm(ray)), 1e-12)
    return float(np.arccos(np.clip(abs(float(normal @ ray)), 0.0, 1.0)))


def detect_marker_poses(image, camera_matrix, dist_coeffs, marker_size: float,
                        dictionary=cv2.aruco.DICT_4X4_50, max_reproj_px: float = 3.0,
                        max_view_angle: float = 1.22, prev_poses: dict = None,
                        max_ambiguity: float = None) -> dict:
    """Return {marker_id: (rvec, tvec)} of each marker in the camera frame (metres).

    Poses are dropped when the corner reprojection error exceeds max_reproj_px or the marker is seen more
    obliquely than max_view_angle (default about 70 deg); pass None to switch a check off.

    prev_poses: {marker_id: (rvec, tvec)} from the last accepted frame. When given, the IPPE solution whose rotation is
    closest to it is used, so a planar-pose flip does not jump the marker normal. max_ambiguity (0..1): drop a marker
    whose two solutions fit almost equally well (best/second reprojection error above it); None keeps it.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary), cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    poses = {}
    if ids is None:
        return poses
    obj = _square_corners(marker_size)
    for c, i in zip(corners, ids.flatten()):
        sols = solve_both(obj, c, camera_matrix, dist_coeffs)
        if not sols:
            continue
        if max_ambiguity is not None and ambiguity_ratio(sols) > max_ambiguity:
            continue
        prev = (prev_poses or {}).get(int(i))
        rvec, tvec = pick_consistent(sols, prev[0] if prev is not None else None)
        if max_reproj_px is not None and reprojection_error(obj, c, rvec, tvec, camera_matrix, dist_coeffs) > max_reproj_px:
            continue
        if max_view_angle is not None and viewing_angle(rvec, tvec) > max_view_angle:
            continue
        poses[int(i)] = (rvec.flatten(), tvec.flatten())
    return poses


def rvec_to_matrix(rvec) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(rvec, dtype=float))[0]


def solve_both(obj, corners, camera_matrix, dist_coeffs):
    """Both IPPE solutions for a square marker as [(rvec, tvec, reproj_px)], best first. A planar marker has two
    poses that explain the corners almost equally well when it is small, far or seen near face-on; the wrong one
    flips the marker normal and shows up as a jump in rotation."""
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, np.asarray(corners).reshape(4, 2), camera_matrix, dist_coeffs,
                                                flags=cv2.SOLVEPNP_IPPE_SQUARE)
    sols = [(r.flatten(), t.flatten(), float(e)) for r, t, e in zip(rvecs, tvecs, np.asarray(errs).flatten())]
    return sorted(sols, key=lambda s: s[2])


def ambiguity_ratio(solutions) -> float:
    """best / second reprojection error, in [0, 1]; close to 1 means the two poses are almost equally likely."""
    if len(solutions) < 2:
        return 0.0
    return float(solutions[0][2] / max(solutions[1][2], 1e-12))


def pick_consistent(solutions, prev_rvec=None):
    """The solution whose rotation is closest to the previous accepted pose (smallest rotation angle between them);
    with no previous pose, the lowest-error one. Returns (rvec, tvec)."""
    if prev_rvec is None:
        return solutions[0][0], solutions[0][1]
    Rp = rvec_to_matrix(prev_rvec)
    def angle(s):
        return float(np.arccos(np.clip((np.trace(Rp.T @ rvec_to_matrix(s[0])) - 1) / 2, -1, 1)))
    s = min(solutions, key=angle)
    return s[0], s[1]
