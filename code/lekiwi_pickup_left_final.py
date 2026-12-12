import json
import time
from pathlib import Path

import cv2
import numpy as np
from box_policy.pickup.fingertip_silhouette import locate_consensus
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig

directory = Path('box_policy/runs/pickup/real')
prefix = f'powered_pickup_left_final_{time.time_ns()}'
report_path = directory / f'{prefix}.json'
home = json.loads((directory/'batch_new_home.json').read_text())['encoders']
front_anchor = [291.,423.]
front_template = cv2.imread(str(directory/'ik_grasp_1796958846733161631_lift_front.jpg'),
                            cv2.IMREAD_GRAYSCALE)[394:454,263:319]
robot = LeKiwi(LeKiwiConfig(port='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E114254-if00',
                            id='my_lekiwi', cameras={}, use_degrees=True))
bus = robot.bus
arm = list(robot.arm_motors)
active = ['arm_shoulder_pan', 'arm_shoulder_lift', 'arm_wrist_flex', 'arm_wrist_roll']
lower = np.array([1985, 1695, 1850, 1750])
upper = np.array([2220, 2360, 2830, 2390])
wrist_goal = np.array([378., 309.75])
report = {'samples': [], 'wrist_goal_px': wrist_goal.tolist(),
          'wrist_goal_reference': 'revised_ik_scene_wrist.jpg'}
cameras = {}
dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
detector = cv2.aruco.ArucoDetector(dictionary)
parameters = cv2.aruco.DetectorParameters()
parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
parameters.errorCorrectionRate = 1.0
wrist_detector = cv2.aruco.ArucoDetector(dictionary, parameters)

def save():
    report_path.write_text(json.dumps(report, indent=2) + '\n')

def encoders():
    q = bus.sync_read('Present_Position', arm, normalize=False, num_retry=2)
    if any(bus.sync_read('Status', arm, normalize=False, num_retry=2).values()):
        raise RuntimeError('Servo reported a fault')
    for name, value in q.items():
        limit = robot.calibration[name]
        if not limit.range_min <= value <= limit.range_max:
            raise RuntimeError(f'{name} left calibrated travel at {value}')
    for name in ('arm_elbow_flex',):
        if abs(q[name]-home[name]) > 12:
            raise RuntimeError(f'{name} drifted from the base pose')
    return q

def find_cube(image, view):
    wrist = view == 'wrist'
    if wrist:
        image = cv2.copyMakeBorder(image, 15, 15, 15, 15, cv2.BORDER_CONSTANT,
                                   value=(220, 220, 220))
    corners, ids, _ = (wrist_detector if wrist else detector).detectMarkers(image)
    if ids is None or list(ids.ravel()).count(1) != 1:
        return None
    corners = corners[list(ids.ravel()).index(1)].reshape(4, 2)
    return (corners.mean(0)-(15 if wrist else 0)).tolist()

def observe(label):
    for _ in range(6):
        if not all([c.grab() for c in cameras.values()]):
            raise RuntimeError('Paired frame capture failed')
    row = {'label': label, 'images': {}, 'cube_px': {}, 'joint_counts': encoders()}
    for view, c in cameras.items():
        ok, img = c.retrieve()
        path = directory / f'{prefix}_{label}_{view}.jpg'
        if not ok or not cv2.imwrite(str(path), img):
            raise RuntimeError(f'{view} capture failed')
        row['images'][view] = str(path)
        row['cube_px'][view] = find_cube(img, view)
    wrist = row['cube_px']['wrist']
    row['wrist_error_px'] = None if wrist is None else float(np.linalg.norm(wrist_goal-wrist))
    report['samples'].append(row)
    save()
    print(label, row['cube_px'], row['wrist_error_px'], flush=True)
    front = row['cube_px']['front']
    if front is None:
        image = cv2.imread(row['images']['front'], cv2.IMREAD_GRAYSCALE)
        region = image[383:465,252:330]
        _, confidence, _, _ = cv2.minMaxLoc(cv2.matchTemplate(region, front_template, cv2.TM_CCOEFF_NORMED))
        row['front_template_score'] = confidence
        if confidence >= .84:
            front = front_anchor
        save()
    if front is None or np.linalg.norm(np.subtract(front, front_anchor)) > 11:
        raise RuntimeError('Target moved in the fixed camera or is occluded')
    torque = bus.sync_read('Torque_Enable', normalize=False, num_retry=2)
    if not all(torque[k] for k in arm) or any(torque[k] for k in robot.base_motors):
        raise RuntimeError('Unexpected arm or wheel power state')
    return row

def move(goal):
    goal = np.asarray(goal, dtype=int)
    if np.any(goal < lower) or np.any(goal > upper):
        raise RuntimeError('Requested pose outside tested hover envelope')
    for _ in range(40):
        q = encoders()
        actual = np.array([q[k] for k in active])
        if np.any(actual < lower-12) or np.any(actual > upper+12):
            raise RuntimeError('Arm moved beyond the hover envelope')
        error = goal-actual
        if np.max(np.abs(error)) <= 8:
            break
        previous = np.array([command[k] for k in active])
        advanced = previous + np.clip(goal-previous, -8, 8)
        settled = np.where(np.abs(error) > 8, advanced + np.clip(error, -8, 8), goal)
        values = np.clip(np.clip(settled, actual-24, actual+24), lower, upper)
        command.update({k: int(v) for k, v in zip(active, values)})
        bus.sync_write('Goal_Position', {k: command[k] for k in active}, normalize=False, num_retry=2)
        time.sleep(.13)
    time.sleep(.18)
    return encoders()

try:
    for name, index in (('front', 0), ('wrist', 2)):
        c = cv2.VideoCapture(index, cv2.CAP_V4L2)
        c.set(3, 640)
        c.set(4, 480)
        c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cameras[name] = c
    bus.connect()
    if not bus.is_calibrated:
        raise RuntimeError('Motor calibration mismatch')
    if any(bus.sync_read('Operating_Mode', arm, normalize=False, num_retry=2).values()):
        raise RuntimeError('Expected position mode')
    expected = json.loads((directory/'ik_grasp_1796958846733161631.json').read_text())
    q = encoders()
    if max(abs(q[k]-expected['carry_encoders'][k]) for k in arm) > 15:
        raise RuntimeError('Arm shifted since the miss')
    torque = bus.sync_read('Torque_Enable', normalize=False)
    if not all(torque[k] for k in arm) or any(torque[k] for k in robot.base_motors):
        raise RuntimeError('Unexpected torque state')
    jaw = 'arm_gripper'
    for _ in range(34):
        q = encoders()
        if q[jaw] >= home[jaw]-7:
            break
        if abs(bus.read('Present_Current', jaw, normalize=False)) > 22:
            raise RuntimeError('Jaw opening obstructed')
        bus.write('Goal_Position', jaw, min(home[jaw]+4,q[jaw]+25), normalize=False)
        time.sleep(.13)
    else:
        raise RuntimeError('Jaw did not reopen')
    pose = observe('resume')
    command = bus.sync_read('Goal_Position', arm, normalize=False, num_retry=2)
    waypoints = [(2020,2148,2160,2026),(2016,2220,2070,2026),(2016,2294,1984,2026)]
    executed = []
    for i, target in enumerate(waypoints):
        q = move(target)
        row = observe(f'hover_{i:02}')
        executed.append(target)
        if max(abs(q[k]-v) for k, v in zip(active, target)) > 19:
            report['stop_reason'] = 'Arm tracking error'
            break
    report['executed_waypoints'] = [list(map(int, target)) for target in executed]
    report['ready_for_camera_review'] = (len(executed) == len(waypoints)
                                         and report['samples'][-1]['cube_px']['wrist'] is not None)
    report['verified_home_hold'] = max(abs(report['samples'][-1]['joint_counts'][k]-home[k])
                                       for k in arm) <= 8
except Exception as exc:
    report['error'] = str(exc)
    raise
finally:
    for c in cameras.values():
        c.release()
    if bus.is_connected:
        bus.disconnect(disable_torque=False)
    save()
    print(report_path, flush=True)
