import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from marker_servo.dls_ik import damping_for, dls_step  # noqa: E402
from marker_servo.kalman import PositionKalman  # noqa: E402
from marker_servo.marker_pose import detect_marker_poses, reprojection_error, rvec_to_matrix, viewing_angle  # noqa: E402
from marker_servo.pbvs import pbvs_twist, rotation_error  # noqa: E402

D, A = [0.1519, 0, 0, 0.11235, 0.08535, 0.0819], [0, -0.24365, -0.21325, 0, 0, 0]
AL = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
LO, HI = np.full(6, -2 * np.pi), np.full(6, 2 * np.pi)


def fk(q):
    T = np.eye(4)
    for i in range(6):
        c, s, ca, sa = np.cos(q[i]), np.sin(q[i]), np.cos(AL[i]), np.sin(AL[i])
        T = T @ np.array([[c, -s * ca, s * sa, A[i] * c], [s, c * ca, -c * sa, A[i] * s], [0, sa, ca, D[i]], [0, 0, 0, 1]])
    return T[:3, 3]


def jac(q, eps=1e-6):
    return np.column_stack([(fk(q + eps * e) - fk(q - eps * e)) / (2 * eps) for e in np.eye(6)])


def test_kalman_smooths_and_gates():
    rng = np.random.default_rng(0)
    kf, truth = PositionKalman(meas_std=0.01), np.array([0.3, 0.1, 0.2])
    raw, filt = [], []
    for k in range(200):
        z = truth + rng.normal(0, 0.01, 3)
        kf.predict(0.05)
        kf.update(z)
        if k > 50:
            raw.append(np.linalg.norm(z - truth)); filt.append(np.linalg.norm(kf.position - truth))
    assert np.mean(filt) < np.mean(raw)
    assert not kf.update(truth + [1.0, 0, 0])          # outlier rejected
    assert not kf.update([np.nan, 0, 0])


def test_kalman_tracks_velocity():
    kf = PositionKalman(meas_std=0.001)
    for k in range(100):
        kf.predict(0.05); kf.update([0.1 * 0.05 * k, 0, 0])
    assert abs(kf.velocity[0] - 0.1) < 0.02


def test_dls_reaches_position_target_with_nullspace():
    q = np.array([0.3, -1.2, 1.4, -1.0, -1.5, 0.2])
    target = fk(q) + np.array([0.03, -0.04, 0.02])
    for _ in range(200):
        dq = dls_step(jac(q), 0.5 * (target - fk(q)), q, LO, HI, null_gain=0.2)
        q = q + dq * 0.1
    assert np.linalg.norm(target - fk(q)) < 1e-3


def test_nullspace_does_not_move_tool():
    q = np.array([0.3, -1.2, 1.4, -1.0, -1.5, 0.2])
    dq = dls_step(jac(q), np.zeros(3), q, np.full(6, -1.0), np.full(6, 1.0), null_gain=1.0)
    assert np.linalg.norm(dq) > 0
    assert np.linalg.norm(jac(q) @ dq) < 1e-6


def test_damping_rises_at_singularity():
    # first three joints only: straight elbow (arm stretched out) is singular, a bent elbow is not
    assert damping_for(jac(np.array([0, -1.2, 1.4, 0, 0, 0.0]))[:, :3]) == 0.0
    assert damping_for(jac(np.array([0, 0, 0, 0, 0, 0.0]))[:, :3]) > 0.0
    assert damping_for(np.eye(3) * 1e-3) > 0.09


def test_pbvs_and_rotation_error():
    v = pbvs_twist([0, 0, 0], [1, 0, 0], v_max=0.1)
    assert abs(np.linalg.norm(v[:3]) - 0.1) < 1e-9 and np.all(v[3:] == 0)
    Rz = cv2.Rodrigues(np.array([0, 0, 0.5]))[0]
    assert np.allclose(rotation_error(np.eye(3), Rz), [0, 0, 0.5], atol=1e-6)
    assert np.allclose(rotation_error(np.eye(3), np.eye(3)), 0)
    Rpi = cv2.Rodrigues(np.array([0, 0, np.pi]))[0]
    assert abs(np.linalg.norm(rotation_error(np.eye(3), Rpi)) - np.pi) < 1e-3


def test_aruco_pose_roundtrip():
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, 200)
    size = 0.1
    img = np.full((480, 640), 255, np.uint8)
    # fronto-parallel at 1.0 m: 600 px/m * 0.1 m = 60 px for the marker, plus a 12 px white quiet zone each side
    small = cv2.resize(cv2.copyMakeBorder(marker, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255), (84, 84))
    img[198:282, 278:362] = small
    poses = detect_marker_poses(img, K, np.zeros(5), size)
    assert 7 in poses
    rvec, tvec = poses[7]
    assert abs(tvec[2] - 1.0) < 0.05 and abs(tvec[0]) < 0.02 and abs(tvec[1]) < 0.02
    assert rvec_to_matrix(rvec).shape == (3, 3)


def test_pose_gating_helpers():
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    obj = np.array([[-.05, .05, 0], [.05, .05, 0], [.05, -.05, 0], [-.05, -.05, 0]], np.float32)
    rvec, tvec = np.zeros(3), np.array([0.0, 0.0, 1.0])
    corners, _ = cv2.projectPoints(obj, rvec, tvec, K, np.zeros(5))
    assert reprojection_error(obj, corners, rvec, tvec, K, np.zeros(5)) < 1e-6
    assert reprojection_error(obj, corners + 5.0, rvec, tvec, K, np.zeros(5)) > 3.0
    assert viewing_angle(rvec, tvec) < 1e-6
    assert abs(viewing_angle(np.array([0.0, np.deg2rad(80), 0.0]), tvec) - np.deg2rad(80)) < 1e-6


def test_oblique_marker_is_dropped():
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, 200)
    img = np.full((480, 640), 255, np.uint8)
    small = cv2.resize(cv2.copyMakeBorder(marker, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255), (84, 84))
    img[198:282, 278:362] = small
    assert 7 in detect_marker_poses(img, K, np.zeros(5), 0.1)
    assert 7 not in detect_marker_poses(img, K, np.zeros(5), 0.1, max_view_angle=0.0)   # any tilt exceeds a zero limit


def test_ur3_kinematics_module_matches_and_jacobian_valid():
    from marker_servo import ur3_kinematics as k
    q = np.array([0.3, -1.2, 1.4, -1.0, -1.5, 0.2])
    assert np.allclose(k.fk(q)[:3, 3], fk(q), atol=1e-9)
    off = (0.0, 0.0, 0.145)
    J = k.position_jacobian(q, off)
    dq = 1e-5 * np.array([1.0, -2.0, 1.0, 0.0, 2.0, 0.0])
    assert np.allclose(k.tcp_position(q + dq, off) - k.tcp_position(q, off), J @ dq, atol=1e-9)


def test_look_down_solution():
    from marker_servo import ur3_kinematics as k
    target = np.array([-0.30, 0.10, 0.45])
    q, ok = k.look_down_q(target, np.array([0.0, -1.3, 1.8, -2.07, -1.5708, 0.0]))
    assert ok
    T = k.fk(q)
    assert np.allclose(T[:3, 3], target, atol=1e-3) and T[2, 2] < -0.999


def test_orientation_hold_keeps_tool_attitude():
    from marker_servo import ur3_kinematics as k
    from marker_servo.dual_servo import ArmModel, ArmServo
    q = np.array([0.3, -1.2, 1.4, -1.0, -1.5, 0.2])
    R0 = k.fk(q)[:3, :3]
    J = k.pose_jacobian(q, (0, 0, 0.145))
    dq = 1e-5 * np.array([1.0, -2.0, 1.0, 0.5, 2.0, 1.0])
    w = (k.fk(q + dq)[:3, :3] @ R0.T)                       # angular velocity from the Jacobian vs finite rotation
    assert np.allclose([w[2, 1] - w[1, 2], w[0, 2] - w[2, 0], w[1, 0] - w[0, 1]], 2 * (J[3:] @ dq), atol=1e-9)
    m = ArmModel(tcp=lambda q: k.tcp_position(q, (0, 0, 0.145)), jacobian=lambda q: k.position_jacobian(q, (0, 0, 0.145)),
                 lower=k.LOWER, upper=k.UPPER, rot_error=lambda q: rotation_error(k.fk(q)[:3, :3], R0),
                 jacobian6=lambda q: k.pose_jacobian(q, (0, 0, 0.145)))
    arm = ArmServo(m, hover=(0, 0, 0), tolerance=1e-3)
    arm.observe(k.tcp_position(q, (0, 0, 0.145)) + [0.05, -0.03, 0.04])
    for _ in range(400):
        q = q + arm.step(q) * 0.05
    assert np.linalg.norm(k.tcp_position(q, (0, 0, 0.145)) - arm.target) < 2e-3
    assert np.linalg.norm(rotation_error(k.fk(q)[:3, :3], R0)) < 0.02


def test_static_kalman_does_not_drift_when_blind():
    for static, expect_drift in ((False, True), (True, False)):
        kf = PositionKalman(meas_std=0.002, static=static)
        for k in range(20):
            kf.predict(0.05); kf.update([0.2 + 0.002 * (k % 2), 0.0, 0.1])     # slightly noisy measurements
        kf.update([0.2, 0.0, 0.1])
        kf.x[3:] = [0.02, 0.0, 0.0] if not static else kf.x[3:]                # a spurious velocity from a bad detection
        p0 = kf.position.copy()
        for _ in range(400):                                                    # 20 s without any measurement
            kf.predict(0.05)
        drift = float(np.linalg.norm(kf.position - p0))
        assert (drift > 0.1) == expect_drift
        if static:
            assert np.allclose(kf.velocity, 0.0)


def test_descent_with_orientation_hold_stays_vertical():
    from marker_servo import ur3_kinematics as k
    from marker_servo.dual_servo import ArmModel, ArmServo
    R = np.diag([-1.0, -1.0, 1.0]); t = np.array([0.0, 0.45, 1.015]); off = (0, 0, 0.145)   # left arm of the dual model
    Rb = np.block([[R, np.zeros((3, 3))], [np.zeros((3, 3)), R]])
    q, ok = k.look_down_q(R.T @ (np.array([0.20, 0.10, 1.417]) - t), np.array([-0.1, -1.63, 0, 1.82, 0, 1.28]))
    assert ok
    R_des = R @ k.fk(q)[:3, :3]
    m = ArmModel(tcp=lambda q: R @ k.tcp_position(q, off) + t, jacobian=lambda q: R @ k.position_jacobian(q, off),
                 lower=k.LOWER, upper=k.UPPER, rot_error=lambda q: rotation_error(R @ k.fk(q)[:3, :3], R_des),
                 jacobian6=lambda q: Rb @ k.pose_jacobian(q, off))
    arm = ArmServo(m, hover=(0, 0, -0.075))
    arm.observe(np.array([0.20, 0.10, 1.157]))
    for _ in range(1200):
        q = q + arm.step(q) * 0.05
    tilt = np.degrees(np.arccos(np.clip(-(R @ k.fk(q)[:3, :3])[2, 2], -1, 1)))
    assert np.linalg.norm(arm.error(q)) < 6e-3 and tilt < 2.0


K_ = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])


def _oblique_corners(angle_deg, dist=1.0, noise=0.0, seed=1):
    from marker_servo.marker_pose import _square_corners
    obj = _square_corners(0.1)
    rvec, tvec = np.array([0.0, np.deg2rad(angle_deg), 0.0]), np.array([0.0, 0.0, dist])
    c, _ = cv2.projectPoints(obj, rvec, tvec, K_, np.zeros(5))
    return obj, c.reshape(4, 2) + np.random.default_rng(seed).normal(0, noise, (4, 2)), rvec, tvec


def test_two_solutions_and_consistent_pick_avoids_flip():
    from marker_servo.marker_pose import ambiguity_ratio, pick_consistent, solve_both, rvec_to_matrix
    obj, corners, rvec, tvec = _oblique_corners(40, noise=0.0)
    sols = solve_both(obj, corners, K_, np.zeros(5))
    assert len(sols) == 2 and sols[0][2] <= sols[1][2] and 0.0 <= ambiguity_ratio(sols) <= 1.0
    # previous pose = truth; the pick must be the solution near truth even if the other has lower error
    r, t = pick_consistent(sols[::-1], rvec)
    assert np.linalg.norm(rvec_to_matrix(r) - rvec_to_matrix(rvec)) < 0.2
    # face-on with noise: the two solutions are nearly equally good
    obj, corners, rvec, tvec = _oblique_corners(3, dist=2.0, noise=1.5)
    assert ambiguity_ratio(solve_both(obj, corners, K_, np.zeros(5))) > 0.3


def test_kalman_gate_rejects_single_flipped_measurement_and_keeps_track():
    from marker_servo.kalman import PositionKalman
    kf = PositionKalman(meas_std=0.005, gate=4.0, static=True)
    for _ in range(20):
        kf.predict(0.05)
        assert kf.update([0.30, 0.10, 0.05])
    kf.predict(0.05)
    assert not kf.update([0.30, 0.10, 0.25])          # a pose flip that moves the estimate 20 cm in height
    assert np.allclose(kf.position, [0.30, 0.10, 0.05], atol=1e-3)
    kf.predict(0.05)
    assert kf.update([0.301, 0.10, 0.051])             # track is still alive


def test_noise_bench_zero_noise_has_no_bias_and_noise_grows_error():
    from marker_servo.noise_bench import pose_error_vs_noise
    rvec, tvec = np.array([0.0, np.deg2rad(20), 0.0]), np.array([0.0, 0.0, 0.6])
    z = pose_error_vs_noise(K_, rvec, tvec, 0.1, 0.0, trials=5)
    n = pose_error_vs_noise(K_, rvec, tvec, 0.1, 1.0, trials=100)
    assert max(abs(x) for x in z["bias"]) < 1e-6 and max(z["std"]) < 1e-6
    assert n["std"][2] > 1e-4


def _marker_image(angle_deg):
    # render the marker with a real perspective warp so detection sees an oblique view
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, 200)
    marker = cv2.copyMakeBorder(marker, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    h = marker.shape[0]
    src = np.float32([[0, 0], [h, 0], [h, h], [0, h]])
    k = np.cos(np.deg2rad(angle_deg))
    dst = np.float32([[320 - 60 * k, 240 - 60 + 8 * (1 - k)], [320 + 60 * k, 240 - 60], [320 + 60 * k, 240 + 60], [320 - 60 * k, 240 + 60 - 8 * (1 - k)]])
    return cv2.warpPerspective(marker, cv2.getPerspectiveTransform(src, dst), (640, 480), borderValue=255)


def test_detect_with_prev_pose_and_ambiguity_gate_still_works():
    img = _marker_image(35)
    base = detect_marker_poses(img, K_, np.zeros(5), 0.1)
    assert 7 in base
    again = detect_marker_poses(img, K_, np.zeros(5), 0.1, prev_poses=base)
    assert 7 in again and np.allclose(again[7][1], base[7][1], atol=0.05)
    # a prior pose is respected: both solutions are real candidates, the one nearest the prior is returned
    assert np.linalg.norm(rvec_to_matrix(again[7][0]) - rvec_to_matrix(base[7][0])) < 0.3
    assert 7 not in detect_marker_poses(img, K_, np.zeros(5), 0.1, max_ambiguity=0.0)   # ratio is always above 0
