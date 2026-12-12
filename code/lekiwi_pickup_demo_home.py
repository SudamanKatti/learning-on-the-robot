import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from box_policy.pickup.fingertip_silhouette import locate_consensus
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig

directory = Path('box_policy/runs/pickup/real')
prefix = f'powered_pickup_demo_home_{time.time_ns()}'
report_path = directory / f'{prefix}.json'
home = json.loads((directory/'batch_new_home.json').read_text())['encoders']
prior = json.loads((directory/'base_camera_sweep_1796953030931341086.json').read_text())['samples'][-1]
robot = LeKiwi(LeKiwiConfig(port='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E114254-if00',
                            id='my_lekiwi', cameras={}, use_degrees=True))
bus = robot.bus
arm = list(robot.arm_motors)
active = ['arm_shoulder_pan', 'arm_shoulder_lift', 'arm_wrist_flex', 'arm_wrist_roll']
lower = np.array([1980, 1690, 1880, 1880])
upper = np.array([2220, 2340, 2820, 2810])
wrist_goal = np.array([378., 309.75])
trial_path = Path(sys.argv[1])
grasp = json.loads(trial_path.read_text())
held = grasp['carry_encoders']
jaw = 'arm_gripper'
wrist_reference = cv2.imread(grasp['frames']['lift'][1], cv2.IMREAD_GRAYSCALE)
if wrist_reference is None:
    raise RuntimeError('Missing verified pickup image')
wrist_patch = wrist_reference[239:366, 349:483]
report = {'samples': [], 'grasp_trial': str(trial_path), 'held_jaw_count': held[jaw]}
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
    if abs(q['arm_elbow_flex']-home['arm_elbow_flex']) > 12:
        raise RuntimeError('Elbow drifted while carrying')
    if abs(q[jaw]-held[jaw]) > 15:
        raise RuntimeError('Jaw position changed while carrying')
    if abs(bus.read('Present_Current', jaw, normalize=False, num_retry=2)) > 30:
        raise RuntimeError('Gripper hold current exceeded the trial limit')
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
    wrist = cv2.imread(row['images']['wrist'], cv2.IMREAD_GRAYSCALE)
    _, similarity, _, location = cv2.minMaxLoc(cv2.matchTemplate(
        wrist[211:394,321:511], wrist_patch, cv2.TM_CCOEFF_NORMED))
    shift = np.array(location)-28
    row['held_cube_match'] = similarity
    row['held_cube_shift_px'] = shift.tolist()
    save()
    print(label, round(similarity, 3), shift.tolist(), flush=True)
    if similarity < .74 or np.linalg.norm(shift) > 19:
        raise RuntimeError('Wrist view no longer verified that the cube was held')
    torque = bus.sync_read('Torque_Enable', normalize=False, num_retry=2)
    if not all(torque[k] for k in arm) or any(torque[k] for k in robot.base_motors):
        raise RuntimeError('Unexpected arm or wheel power state')
    return row

def move(goal):
    goal = np.asarray(goal, dtype=int)
    if np.any(goal < lower) or np.any(goal > upper):
        raise RuntimeError('Requested pose outside tested hover envelope')
    for _ in range(45):
        q = encoders()
        actual = np.array([q[k] for k in active])
        if np.any(actual < lower-12) or np.any(actual > upper+12):
            raise RuntimeError('Arm moved beyond the hover envelope')
        error = goal-actual
        if np.max(np.abs(error)) <= 8:
            break
        previous = np.array([command[k] for k in active])
        advanced = previous + np.clip(goal-previous, -8, 8)
        max_correction = np.array([8, 17, 10, 8])
        settled = np.where(np.abs(error) > 8,
                           advanced + np.clip(error, -max_correction, max_correction), goal)
        max_lag = np.array([24, 34, 26, 24])
        values = np.clip(np.clip(settled, actual-max_lag, actual+max_lag), lower, upper)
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
    pose = observe('before_carry')
    q = pose['joint_counts']
    if max(abs(q[k]-held[k]) for k in arm) > 13:
        raise RuntimeError('Lift pose shifted before the carry')
    if bus.read('Torque_Limit', jaw, normalize=False) != grasp['carry_jaw_torque_limit']:
        raise RuntimeError('Expected the force-limited grasp to remain active')
    command = bus.sync_read('Goal_Position', arm, normalize=False, num_retry=2)
    if command[jaw] != grasp['carry_jaw_goal']:
        raise RuntimeError('Jaw holding command changed before carry')
    pan, shoulder, wrist, roll = (q[k] for k in active)
    route = [(pan,min(2190,shoulder),max(2100,wrist),roll),
             (pan,2140,2140,roll),(pan,2090,2200,roll),(pan,2045,2260,roll),
             (pan,2045,2260,round((roll+2079)/2)),(pan,2045,2260,2079),
             (2090,1990,2350,2079),(2130,1910,2500,2079),
             (2160,1850,2635,2079),(2190,1800,2740,2079),[home[k] for k in active]]
    for i, target in enumerate(route):
        move(target)
        row = observe(f'return_{i}')
        if max(abs(row['joint_counts'][k]-v) for k, v in zip(active, target)) > 29:
            raise RuntimeError('Return tracking failed')
    report['verified_home_hold'] = max(abs(report['samples'][-1]['joint_counts'][k]-home[k])
                                       for k in arm if k != jaw) <= 8
    report['cube_held_at_home'] = report['verified_home_hold'] and report['samples'][-1]['held_cube_match'] >= .74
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
