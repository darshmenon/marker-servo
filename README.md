# marker-servo

Small, ROS-free building blocks for marker-based visual servoing of one or two robot arms. Pure Python with NumPy and OpenCV.

<p align="center"><img src="assets/dual_marker_servo.gif" alt="Two UR3 arms servoing to two ArUco markers from their wrist cameras" width="560"></p>

*Two UR3 arms servo to their own ArUco marker from wrist cameras (Gazebo). Top: two fixed views, bottom: the wrist cameras.*

## Modules

| Module | What it does |
|---|---|
| `marker_pose` | ArUco detection and pose (`solvePnP`, IPPE square). Drops poses with a high corner reprojection error or an oblique viewing angle. |
| `kalman` | Constant-velocity Kalman filter with an innovation gate; `static=True` for targets that do not move (no velocity extrapolation while the marker is hidden). |
| `pbvs` | Position-based visual servoing twist and rotation error. |
| `dls_ik` | Damped least-squares inverse kinematics with singularity-adaptive damping and null-space joint centring. |
| `dual_servo` | Per-arm servo loops, arrival-time synchronisation of two arms, inter-arm distance guard, optional orientation hold (6D task). |
| `ur3_kinematics` | UR3 forward kinematics, position and 6D Jacobians, look-down pose solver. Replace it with your own arm model; `dual_servo` only needs a tcp function and a Jacobian. |

## Use

```python
from marker_servo.dual_servo import ArmModel, ArmServo, DualServo

arm = ArmServo(ArmModel(tcp=my_fk, jacobian=my_jacobian, lower=lo, upper=hi), hover=(0, 0, 0.12))
arm.observe(marker_position_in_world)        # every camera frame
dq = arm.step(q)                             # joint velocity toward marker + hover offset
```

## Tests

```bash
pip install numpy opencv-contrib-python pytest
pytest tests
```

## Status

Used in simulation with two UR3 arms: both tool tips reach their markers within 1 mm in XY and about 8 mm in height. Grasping and lifting an object with both hands is not yet reliable. The ROS 2 nodes that wrap these modules live in the [UR3 pick and place](https://github.com/darshmenon/UR3_ROS2_PICK_AND_PLACE) repository.

MIT licence.
