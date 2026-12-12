"""Build a sparse pickup preview using the POOL typing solver and paired views."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

from box_policy.pickup.camera_waypoint_overlay import optical_ray
from box_policy.pickup.real_joint_plan import ARM_NAMES

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'course'), str(ROOT/'course/ros_ws/src/arm_control')]
from arm_control.kinematics import forward_kinematics, inverse_kinematics


def main():
    out = ROOT/'box_policy/runs/pickup/real'
    intr = yaml.safe_load((ROOT/'assignment4/config/camera_intrinsics.yaml').read_text())
    mount = json.loads((ROOT/'assignment4/config/real_camera_mount.json').read_text())
    K = np.asarray(intr['camera_matrix']['data']).reshape(3, 3)
    D = np.asarray(intr['distortion_coefficients']['data'])
    front = cv2.imread(str(out/'scene3d_live_front.jpg'))
    wrist = cv2.imread(str(out/'scene3d_live_wrist.jpg'))
    # Manually observed top edge of the front-face black square. The lower
    # edge is clipped, so approximate axial depth using the prior tag scale.
    edge = np.array([[340., 404.], [411., 405.]])
    rays = optical_ray(edge, K, D)
    optical_depth = .008632256 / np.linalg.norm(rays[1]-rays[0])
    pitch = np.radians(mount['pitch_up_deg'])
    base_from_optical = np.array([[0, np.sin(pitch), np.cos(pitch)],
                                  [-1, 0, 0],
                                  [0, -np.cos(pitch), np.sin(pitch)]])
    origin = np.asarray(mount['translation_m'])
    tag = origin + base_from_optical @ (optical_depth*rays.mean(0))
    size = .03
    cube = np.array([tag[0]+size/2, tag[1], size/2])
    q = json.loads((out/'scene3d_live_q.json').read_text())
    start = np.array([q[k] for k in ARM_NAMES])
    tip, direction = forward_kinematics(start)
    points = [('hover', cube+[0,0,.045]), ('near', cube+[0,0,.025]),
              ('contact', cube+[0,0,.008]), ('lift', cube+[0,0,.05])]
    stages = []
    from lekiwi_sim.arm_model import JOINT_LIMITS_DEG
    calibration = json.loads((Path.home()/'.cache/huggingface/lerobot/calibration/robots/lekiwi/my_lekiwi.json').read_text())
    half = np.array([(calibration[k]['range_max']-calibration[k]['range_min'])*180/4095 for k in ARM_NAMES[:5]])
    low = np.maximum(-half, JOINT_LIMITS_DEG[:,0])
    high = np.minimum(half, JOINT_LIMITS_DEG[:,1])
    low[2] = max(low[2], start[2]-8*360/4095)
    previous = start[:5]
    constrained = start[:5].copy()
    constrained_path_valid = True
    for label, goal in points:
        angles, error = inverse_kinematics(goal, np.array([0.,0.,-1.]), start)
        position, axis = forward_kinematics(angles)
        stages.append(dict(stage=label, xyz_base_m=goal.tolist(), achieved_xyz_m=position.tolist(),
                           joint_deg=angles.tolist(), residual_mm=error*1000,
                           direction_error_deg=float(np.degrees(np.arccos(np.clip(-axis[2],-1,1)))),
                           outward_elbow_deg=max(0.,float(angles[2]-previous[2])),
                           elbow_delta_deg=float(angles[2]-previous[2])))
        previous = angles
        upper = high.copy()
        upper[2] = min(upper[2], constrained[2])

        def residual(candidate):
            candidate_tip, candidate_axis = forward_kinematics(candidate)
            return np.r_[candidate_tip-goal, .04*(candidate_axis-[0,0,-1])]

        free = upper-low > 1e-7
        fixed = np.clip(constrained,low,upper)
        def expand(values):
            result = fixed.copy()
            result[free] = values
            return result

        bounded = least_squares(lambda v: residual(expand(v)), fixed[free],
                                bounds=(low[free],upper[free]),max_nfev=100)
        next_angles = expand(bounded.x)
        bounded_tip, bounded_axis = forward_kinematics(next_angles)
        position_error = float(np.linalg.norm(bounded_tip-goal))
        direction_error = float(np.degrees(np.arccos(np.clip(-bounded_axis[2],-1,1))))
        constrained_path_valid &= position_error <= .005 and direction_error <= 10
        stages[-1].update(bounded_joint_deg=next_angles.tolist(),
                          bounded_residual_mm=position_error*1000,
                          bounded_direction_error_deg=direction_error)
        if constrained_path_valid:
            constrained = next_angles
        optical = base_from_optical.T @ (goal-origin)
        if optical[2] > 0:
            uv = cv2.projectPoints(optical[None],np.zeros(3),np.zeros(3),K,D)[0].ravel()
            if np.all((uv >= 0) & (uv < [640,480])):
                pixel = tuple(np.rint(uv).astype(int))
                cv2.circle(front,pixel,5,(0,220,255),-1)
                cv2.putText(front,label,pixel,0,.55,(0,220,255),1)
    # Wrist view is an independent visual check, without metric registration.
    cv2.circle(wrist,(310,109),6,(0,220,255),2)
    cv2.circle(wrist,(380,314),6,(0,255,0),2)
    cv2.arrowedLine(wrist,(310,109),(380,314),(0,220,255),2)
    cv2.putText(front,'POOL IK points | provisional scale',(10,25),0,.6,(0,220,255),2)
    cv2.putText(wrist,'Cube toward jaw gap | image only',(10,25),0,.6,(0,220,255),2)
    cv2.imwrite(str(out/'pool_pickup_camera_overlay.jpg'),np.hstack((front,wrist)))
    report=dict(front_tag_depth_m=float(optical_depth), assumed_tag_width_m=.008632256,
                cube_center_base_m=cube.tolist(), measured_joint_values=start.tolist(),
                fk_fixed_tip_base_m=tip.tolist(), fk_direction=direction.tolist(),
                source_typing_solver='course/ros_ws/src/arm_control/arm_control/kinematics.py',
                wrist_metric_registration_verified=False, motor_commands_sent=False, modeled_path_feasible=constrained_path_valid, stages=stages)
    (out/'pool_pickup_waypoints.json').write_text(json.dumps(report,indent=2))
    print('Depth',optical_depth,'IK errors mm',[(x['stage'],round(x['residual_mm'],1)) for x in stages])


if __name__ == '__main__':
    main()
