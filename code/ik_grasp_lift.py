"""Attended force-limited grasp and differential IK lift from a checked scene."""
import argparse
import json
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig

from box_policy.pickup.bounded_lift_ik import lift_delta
from box_policy.pickup.course_model import CoursePickupEnv
from box_policy.pickup.native_grasp_preflight import verified_return
from box_policy.pickup.real_joint_plan import ARM_NAMES


def return_resume_index(plan, prior_path):
    if prior_path is None:
        return 0
    runs = []
    seen = set()
    while prior_path is not None:
        path = prior_path.resolve()
        if path in seen or len(seen) >= len(plan['packets']):
            raise ValueError('Invalid return history chain')
        seen.add(path)
        prior = json.loads(path.read_text())
        if (prior.get('source') != 'real_robot_checked_return'
                or prior.get('error') != 'Return servo tracking did not settle'):
            raise ValueError('Only a logged servo tracking stop can be resumed')
        runs.append(prior)
        prior_path = Path(prior['prior_run']) if prior.get('prior_run') else None

    previous = plan['initial_encoder_counts']
    cursor = 0
    for run in reversed(runs):
        if run.get('resumed_packets', 0) != cursor:
            raise ValueError('Return logs do not form a continuous prefix')
        for event in run['goals']:
            if cursor >= len(plan['packets']):
                raise ValueError('Return history exceeds the checked trajectory')
            checked = plan['packets'][cursor]
            target = checked['encoder_counts']
            changed = {k: target[k] for k in ARM_NAMES if k != 'arm_elbow_flex' and target[k] != previous[k]}
            if (event['stage'] != checked['stage'] or event['goal_counts'] != changed
                    or 'write_end_s' not in event):
                raise ValueError('Prior execution is not a checked trajectory prefix')
            previous = target
            cursor += 1
    if not 0 < cursor < len(plan['packets']):
        raise ValueError('No remaining checked packets to resume')
    return cursor


def execute_return_packets(robot, plan, log, resume_index=0):
    """Replay only the existing CAD-checked path, using current servo feedback."""
    bus = robot.bus
    wheels = list(robot.base_motors)
    arm = list(ARM_NAMES)
    jaw = 'arm_gripper'
    elbow = 'arm_elbow_flex'
    previous = (plan['packets'][resume_index-1]['encoder_counts'] if resume_index
                else plan['initial_encoder_counts'])
    parked = bus.sync_read('Present_Position', wheels, normalize=False)
    if not bus.is_calibrated or any(bus.sync_read('Operating_Mode', arm, normalize=False).values()):
        raise RuntimeError('Return needs calibrated arm servos in position mode')

    def feedback():
        started = time.monotonic()
        torque = bus.sync_read('Torque_Enable', normalize=False)
        q = bus.sync_read('Present_Position', arm, normalize=False)
        wheel = bus.sync_read('Present_Position', wheels, normalize=False)
        speed = bus.sync_read('Present_Velocity', wheels, normalize=False)
        status = bus.sync_read('Status', arm, normalize=False)
        jaw_current = bus.read('Present_Current', jaw, normalize=False)
        log['feedback'].append(dict(read_begin_s=started, read_end_s=time.monotonic(), arm=q,
                                    wheel=wheel, wheel_speed=speed, torque=torque,
                                    arm_status=status, jaw_current=jaw_current))
        if not all(torque[k] for k in arm) or any(torque[k] for k in wheels):
            raise RuntimeError('Arm holding or wheel torque state changed during return')
        if wheel != parked or any(speed.values()):
            raise RuntimeError('Wheel feedback changed during return')
        if any(status.values()) or abs(jaw_current) > 22:
            raise RuntimeError('Servo fault or excessive jaw current during return')
        if any(not robot.calibration[k].range_min <= q[k] <= robot.calibration[k].range_max for k in arm):
            raise RuntimeError('Arm feedback outside calibrated travel')
        return q

    # Match the native approach's eight-count arm settle window and seven-count jaw window.
    tolerance = {k: 8 for k in arm}
    tolerance.update({jaw: 7, elbow: 2})
    if resume_index >= 28:
        report_path = (Path(__file__).resolve().parents[1] / 'runs/pickup/native_grasp_preflight'
                       / 'return_shoulder_tracking_cad_check.json')
        report = json.loads(report_path.read_text())
        if (report['first_remaining_packet'] != 29 or report['collision_samples'] != 0
                or report['limit_violations'] != 0 or report['sampled_joint_offsets_counts'] != [8, 12, 2, 8, 8, 7]):
            raise RuntimeError('The remaining return tracking corridor did not pass its CAD check')
        tolerance['arm_shoulder_lift'] = 12
    log['tracking_tolerance_counts'] = tolerance

    def settled(q, goal):
        return all(abs(q[k] - goal[k]) <= tolerance[k] for k in arm)

    def settle(goal):
        deadline = time.monotonic() + .65
        q = feedback()
        while not settled(q, goal):
            if time.monotonic() >= deadline:
                raise RuntimeError('Return servo tracking did not settle')
            time.sleep(.04)
            q = feedback()
        return q

    if not settled(feedback(), previous):
        raise RuntimeError('Arm is outside the CAD-checked return start')
    for row in plan['packets'][resume_index:]:
        target = row['encoder_counts']
        q = settle(previous)
        # The recorded return held the elbow on its existing target.
        changed = {k: target[k] for k in arm if k != elbow and target[k] != previous[k]}
        if any(abs(value - previous[k]) > 8 or abs(value - q[k]) > 8 + tolerance[k]
               or not robot.calibration[k].range_min <= value <= robot.calibration[k].range_max
               for k, value in changed.items()):
            raise RuntimeError('Return packet exceeds its checked per-step bounds')
        if changed:
            event = dict(stage=row['stage'], goal_counts=changed, write_begin_s=time.monotonic())
            log['goals'].append(event)
            bus.sync_write('Goal_Position', changed, normalize=False)
            event['write_end_s'] = time.monotonic()
            time.sleep(plan['planned_period_s'])
        previous = target
    log['final_encoders'] = settle(plan['scene_reference']['encoders'])


def run_checked_return(preview_path, prior_path=None):
    from box_policy.pickup.build import CALIB

    plan = verified_return(preview_path, CALIB)
    resume_index = return_resume_index(plan, prior_path)
    robot = LeKiwi(LeKiwiConfig(
        port='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E114254-if00',
        id='my_lekiwi', cameras={}, use_degrees=True))
    log = dict(source='real_robot_checked_return', trajectory=str(preview_path), resumed_packets=resume_index,
               prior_run=str(prior_path) if prior_path else None,
               feedback=[], goals=[], grasp_attempted=False)
    out = Path(__file__).resolve().parents[1] / 'runs/pickup/real'
    path = out / f'native_return_{time.time_ns()}.json'
    began = time.monotonic()
    try:
        robot.bus.connect()
        execute_return_packets(robot, plan, log, resume_index)
    except Exception as error:
        log['error'] = str(error)
        raise
    finally:
        log['elapsed_s'] = time.monotonic() - began
        try:
            if robot.bus.is_connected:
                robot.bus.disconnect(disable_torque=False)
        finally:
            path.write_text(json.dumps(log, indent=2) + '\n')
            print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', required=True)
    parser.add_argument('--return-preview', type=Path,
                        help='Replay the checked native approach only. Grasp is a separate run.')
    parser.add_argument('--return-site-confirmed', action='store_true',
                        help='On-site confirmation of E-stop, parked base and cleared return sweep')
    parser.add_argument('--return-resume', type=Path, help='Resume a logged tracking stop on the checked path')
    parser.add_argument('--scene', type=Path)
    parser.add_argument('--descent-counts', type=int, choices=(-28, 0, 8, 16, 28, 54), default=0)
    parser.add_argument("--close-counts", type=int, choices=(140, 200, 350), default=140)
    parser.add_argument("--pitch-counts", type=int, choices=(-20, -8, 0, 8, 20), default=0)
    parser.add_argument("--pan-counts", type=int, choices=(-48, -24, 0, 24, 48), default=0)
    parser.add_argument("--elbow-counts", type=int, choices=(-36, -18, -8, 0), default=0)
    parser.add_argument("--roll-counts", type=int, choices=(-12, 0, 12), default=0)
    parser.add_argument("--approach-only", action="store_true")
    parser.add_argument("--open-counts", type=int, choices=(0, 250, 350), default=0)
    parser.add_argument("--forward-mm", type=int, choices=(0, 4, 8), default=0)
    parser.add_argument("--reacquire-wrist", action="store_true")
    parser.add_argument("--return-after-approach", action="store_true")
    parser.add_argument("--keep-arm-powered", action="store_true")
    parser.add_argument("--settle-grasp", action="store_true",
                        help="Let the force-limited fingers settle and start the lift gently")
    parser.add_argument("--extra-lift-steps", type=int, choices=(0, 3, 6), default=0,
                        help="Continue the bounded lift for a few more IK steps")
    parser.add_argument("--hold-after-lift", action="store_true",
                        help="Keep the gripper closed at the lift pose for an attended carry")
    args = parser.parse_args()
    if args.return_preview:
        if not args.return_site_confirmed or args.scene:
            parser.error('Return requires --return-site-confirmed and runs separately from --scene')
        run_checked_return(args.return_preview, args.return_resume)
        return
    if args.return_site_confirmed or args.return_resume:
        parser.error('Return confirmation and resume require --return-preview')
    if args.hold_after_lift and (not args.keep_arm_powered or args.approach_only):
        parser.error("--hold-after-lift requires a powered grasp and lift")
    if args.reacquire_wrist and not args.approach_only:
        parser.error("Wrist reacquisition permits approach only")
    out = Path(__file__).resolve().parents[1] / 'runs/pickup/real'
    if args.scene:
        scene = json.loads(args.scene.read_text())
        expected = scene['encoders']
        reference_paths = [out / path for path in scene['reference_frames']]
        views = scene['target_patches']
    else:
        expected = json.loads((out / 'revised_ik_scene.json').read_text())
        reference_paths = [out / f'revised_ik_scene_{view}.jpg' for view in ('front', 'wrist')]
        views = [(271,367,375,478), (323,273,441,435)]
    robot = LeKiwi(LeKiwiConfig(
        port='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E114254-if00',
        id='my_lekiwi', cameras={}, use_degrees=True))
    bus = robot.bus
    names = list(ARM_NAMES)
    jaw = 'arm_gripper'
    elbow = 'arm_elbow_flex'
    elbow_ceiling = None
    camera = [cv2.VideoCapture(f'/dev/video{i}', cv2.CAP_V4L2) for i in (0,2)]
    for c in camera:
        c.set(3,640)
        c.set(4,480)
        c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    env = CoursePickupEnv(render_observations=False)
    run = str(time.time_ns())
    log = {'frames': {}, 'trace': [], 'success': None, 'source': 'real_robot',
           'feedback_timing': [], 'goal_timing': []}
    log['descent_counts'] = args.descent_counts
    log["close_counts"] = args.close_counts
    log["pitch_counts"] = args.pitch_counts
    log["pan_counts"] = args.pan_counts
    log["elbow_counts"] = args.elbow_counts
    log["roll_counts"] = args.roll_counts
    log["forward_mm"] = args.forward_mm
    log["extra_lift_steps"] = args.extra_lift_steps
    lift_travel = 78 + 6 * args.extra_lift_steps
    root = Path(__file__).resolve().parents[2]
    import yaml
    cinfo = yaml.safe_load((root/'assignment4/config/camera_intrinsics.yaml').read_text())
    matrix = np.asarray(cinfo['camera_matrix']['data']).reshape(3, 3)
    distortion = np.asarray(cinfo['distortion_coefficients']['data'])
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    tag_width_m = .008632256
    x0, y0, x1, y1 = views[0]
    log['phase_observations'] = {}
    active = False
    torque_limit = None

    def read():
        start = time.monotonic()
        measured = bus.sync_read('Present_Position', names, normalize=False)
        log['feedback_timing'].append({'read_begin_s': start, 'read_end_s': time.monotonic(),
                                       'encoder_counts': dict(measured)})
        return measured

    def send_goal(counts):
        start = time.monotonic()
        if len(counts) == 1:
            motor, count = next(iter(counts.items()))
            bus.write('Goal_Position', motor, count, normalize=False)
        else:
            bus.sync_write('Goal_Position', counts, normalize=False)
        log['goal_timing'].append({'write_begin_s': start, 'write_end_s': time.monotonic(),
                                   'goal_counts': dict(counts)})

    def write_positions(target):
        nonlocal elbow_ceiling
        packet = dict(target)
        measured = bus.read('Present_Position', elbow, normalize=False)
        packet[elbow] = min(packet[elbow], measured,
                            measured if elbow_ceiling is None else elbow_ceiling)
        limits = robot.calibration[elbow]
        if not limits.range_min <= packet[elbow] <= limits.range_max:
            raise RuntimeError('No inward elbow command within the configured travel')
        send_goal(packet)
        elbow_ceiling = packet[elbow]

    def snapshot(name):
        images = []
        captured = {}
        frame_intervals = {}
        # Flush both streams together instead of serially waiting on each.
        for _ in range(8):
            for c, view in zip(camera, ('front', 'wrist')):
                begin = time.monotonic()
                grabbed = c.grab()
                frame_intervals[view] = (grabbed, begin, time.monotonic())
        valid = [frame_intervals[view][0] for view in ('front', 'wrist')]
        for c, ok, view in zip(camera, valid, ('front', 'wrist')):
            decoded, frame = c.retrieve() if ok else (False, None)
            if not decoded:
                raise RuntimeError(f'{view} camera unavailable')
            path = out / f'ik_grasp_{run}_{name}_{view}.jpg'
            if not cv2.imwrite(str(path), frame):
                raise RuntimeError(f'Could not save {view} frame')
            images.append(str(path))
            captured[view] = frame
        log['frames'][name] = images
        encoders = read()
        angles = {}
        for joint, count in encoders.items():
            limits = robot.calibration[joint]
            low, high = limits.range_min, limits.range_max
            angles[joint] = (100*(count-low)/(high-low) if joint == jaw
                             else (count-(low+high)/2)*360/4095)
        row = {'monotonic_s': time.monotonic(), 'encoders': encoders,
               'camera_host_grab_intervals_s': {view: values[1:] for view, values in frame_intervals.items()},
               'joint_degrees_gripper_percent': angles, 'cube_range_m': None}
        corners, ids, _ = detector.detectMarkers(captured['front'])
        if ids is not None:
            matches = [p.reshape(4, 2) for tag, p in zip(ids.ravel(), corners) if tag == 1
                       and x0-20 <= p[..., 0].mean() <= x1+20
                       and y0-100 <= p[..., 1].mean() <= min(y1+20,480)]
            if len(matches) == 1:
                h = tag_width_m/2
                obj = np.array([[-h,h,0],[h,h,0],[h,-h,0],[-h,-h,0]])
                ok, rv, tv = cv2.solvePnP(obj, matches[0], matrix, distortion,
                                          flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if ok and tv[2,0] > 0:
                    projected = cv2.projectPoints(obj, rv, tv, matrix, distortion)[0].reshape(4,2)
                    err = float(np.linalg.norm(projected-matches[0],axis=1).mean())
                    if err <= 2:
                        row.update(cube_range_m=float(np.linalg.norm(tv)),
                                   optical_depth_m=float(tv[2,0]), reprojection_px=err,
                                   assumed_tag_width_m=tag_width_m)
        log['phase_observations'][name] = row
        return images

    def fingertip_jacobian(encoders, indices, orientation=False):
        q = []
        for k in names:
            cal = robot.calibration[k]
            low, high = cal.range_min, cal.range_max
            raw = encoders[k]
            value = 100*(raw-low)/(high-low) if k == jaw else (raw-(low+high)/2)*360/4095
            q.append(value)
        env.data.qpos[env.qadr] = env.to_model(np.asarray(q))
        mujoco.mj_forward(env.model, env.data)
        site = env.model.site('fingertip').id
        jac = np.zeros((3,env.model.nv))
        rotational = np.zeros_like(jac)
        mujoco.mj_jacSite(env.model, env.data, jac, rotational, site)
        signs = env.native_joint_sign[indices]
        translation = jac[:, env.dadr[indices]] * signs
        if orientation:
            return translation, rotational[:, env.dadr[indices]] * signs
        return translation

    def lifted_direction(encoders, height=.002):
        indices = [1, 3]
        pos = fingertip_jacobian(encoders, indices)
        radians_per_count = np.radians(360 / 4095)
        lower, upper = [], []
        for i in indices:
            name = names[i]
            calibration = robot.calibration[name]
            current = encoders[name]
            lower.append(max(-10, calibration.range_min-current, start[name]-lift_travel-current))
            upper.append(min(10, calibration.range_max-current, start[name]+lift_travel-current))
        if any(lo > 0 or hi < 0 for lo, hi in zip(lower, upper)):
            raise RuntimeError('Lift starting pose is outside the allowed envelope')
        move, _ = lift_delta(pos, np.asarray(lower)*radians_per_count,
                            np.asarray(upper)*radians_per_count, height=height)
        counts = np.rint(move/radians_per_count).astype(int)
        if (pos @ (counts*radians_per_count))[2] <= 0:
            raise RuntimeError('No upward IK step available within the lift bounds')
        return {names[i]: int(value) for i, value in zip(indices, counts)}

    try:
        bus.connect()
        torque = bus.sync_read('Torque_Enable', normalize=False)
        arm_is_holding = args.keep_arm_powered and all(torque[k] == 1 for k in names)
        wheels_disabled = not any(torque[k] for k in robot.base_motors)
        if not bus.is_calibrated or not wheels_disabled or (any(torque.values()) and not arm_is_holding):
            raise RuntimeError('Unexpected motor state')
        if any(bus.sync_read('Operating_Mode',names,normalize=False).values()):
            raise RuntimeError('Expected position modes')
        start = read()
        for k in names:
            cal = robot.calibration[k]
            if not cal.range_min <= start[k] <= cal.range_max or abs(start[k]-expected[k]) > 17:
                raise RuntimeError(f'Live pose differs from the observed grasp at {k}')
        initial = snapshot('before')
        scores = []
        checks = list(zip(reference_paths, initial, views))
        for reference_path, input_path, (x0,y0,x1,y1) in checks[:1] if args.reacquire_wrist else checks:
            ref = cv2.imread(str(reference_path),0)
            fr = cv2.imread(input_path,0)
            if ref is None or fr is None or ref.shape != fr.shape:
                raise RuntimeError('Missing matching grasp reference view')
            target = ref[y0:y1,x0:x1]
            margin = 8 if reference_path == reference_paths[0] else 38
            region = fr[max(y0-margin,0):y1+margin,max(x0-margin,0):x1+margin]
            matches = []
            for scale in ((1.,) if margin == 8 else (.85, .95, 1., 1.05, 1.15)):
                patch = cv2.resize(target, None, fx=scale, fy=scale)
                if all(a >= b for a,b in zip(region.shape, patch.shape)):
                    matches.append(float(cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED).max()))
            scores.append(max(matches, default=-1.))
        log['pre_motion_cube_match'] = scores
        if min(scores) < .82:
            raise RuntimeError('Cube moved relative to the checked grasp scene')
        closed = start.copy()
        cal = robot.calibration[jaw]
        close_goal = max(cal.range_min+40,start[jaw]-args.close_counts)
        open_baseline = start[jaw]
        if arm_is_holding:
            elbow_ceiling = bus.read('Goal_Position', elbow, normalize=False)
            held_jaw = bus.read('Goal_Position', jaw, normalize=False)
            if 0 <= held_jaw-start[jaw] <= 18:
                open_baseline = held_jaw
        write_positions(start)
        active = True
        if not arm_is_holding:
            bus.sync_write('Torque_Enable',dict.fromkeys(names,1),normalize=False)
        time.sleep(.2)
        torque_limit = bus.read('Torque_Limit',jaw,normalize=False)
        bus.write('Torque_Limit',jaw,min(torque_limit,280),normalize=False)
        open_goal = min(cal.range_max - 4, open_baseline + args.open_counts)
        if args.open_counts:
            for _ in range(38):
                q = read()
                if any(bus.sync_read('Status', names, normalize=False).values()) or abs(bus.read('Present_Current', jaw, normalize=False)) > 22:
                    raise RuntimeError('Jaw fault or excess current while opening')
                if any(abs(q[k]-start[k]) > 18 for k in names if k != jaw):
                    raise RuntimeError('Arm shifted during opening')
                if q[jaw] >= open_goal-8:
                    break
                send_goal({jaw: min(open_goal, q[jaw]+24)})
                time.sleep(.12)
            else:
                raise RuntimeError('Jaw opening did not settle')
            snapshot('open')
        shoulder = 'arm_shoulder_lift'
        approach = {**start, jaw:open_goal}
        approach[shoulder] += args.descent_counts
        wrist = 'arm_wrist_flex'
        approach[wrist] += args.pitch_counts
        pan = "arm_shoulder_pan"
        approach[pan] += args.pan_counts
        approach[elbow] += args.elbow_counts
        roll = "arm_wrist_roll"
        approach[roll] += args.roll_counts
        approach_joints = (pan, shoulder, elbow, wrist, roll)
        if args.forward_mm:
            indices = list(range(5))
            radians_per_count = np.radians(360 / 4095)
            linear, angular = fingertip_jacobian(approach, indices, orientation=True)
            # Hold tool orientation softly while solving the whole arm together.
            jac = np.vstack((linear, .04 * angular)) * radians_per_count
            lower, upper = [], []
            for k in names[:5]:
                limits = robot.calibration[k]
                lower.append(max(limits.range_min, start[k]-48) - approach[k])
                ceiling = start[k] if k == elbow else start[k]+48
                upper.append(min(limits.range_max, ceiling) - approach[k])
            if any(lo >= hi for lo, hi in zip(lower, upper)):
                raise RuntimeError('No valid coordinated approach envelope')
            fit = lsq_linear(np.vstack((jac, .00005*np.eye(5))),
                             np.r_[args.forward_mm/1000, np.zeros(10)],
                             bounds=(lower, upper))
            if not fit.success:
                raise RuntimeError('Coordinated approach IK failed')
            delta = np.rint(fit.x).astype(int)
            predicted = linear @ (delta*radians_per_count)
            if predicted[0] <= .00025:
                raise RuntimeError('No useful forward step within joint limits')
            for k, value in zip(names[:5], delta):
                approach[k] += int(value)
            log['forward_ik_counts'] = dict(zip(names[:5], delta.tolist()))
            log['predicted_forward_displacement_m'] = predicted.tolist()
        for k in approach_joints:
            cal_k = robot.calibration[k]
            if not cal_k.range_min <= approach[k] <= cal_k.range_max:
                raise RuntimeError(f'Approach exceeds travel for {k}')
        if approach != start:
            for step in range(1, 5):
                q = read()
                if any(bus.sync_read('Status', names, normalize=False).values()):
                    raise RuntimeError('Servo fault during approach')
                if any(abs(q[k]-start[k]) > 60 for k in approach_joints):
                    raise RuntimeError('Unexpected approach excursion')
                command = {k: start[k]+round((approach[k]-start[k])*step/4) for k in names}
                write_positions(command)
                time.sleep(.18)
            settling_command = command.copy()
            for _ in range(12):
                q = read()
                if any(bus.sync_read('Status', names, normalize=False).values()):
                    raise RuntimeError('Servo fault while settling')
                if any(abs(q[k]-start[k]) > 60 for k in approach_joints):
                    raise RuntimeError('Unexpected excursion while settling')
                if max(abs(q[k]-approach[k]) for k in approach_joints) <= 10:
                    break
                for k in (shoulder, wrist):
                    if approach[k] == start[k]:
                        continue
                    limits = robot.calibration[k]
                    correction = int(np.clip(approach[k]-q[k], -3, 3))
                    settling_command[k] = int(np.clip(
                        settling_command[k]+correction,
                        max(limits.range_min, approach[k]-8, min(start[k]-48, approach[k])),
                        min(limits.range_max, approach[k]+8, max(start[k]+48, approach[k])),
                    ))
                write_positions(settling_command)
                time.sleep(.1)
            q = read()
            log['approach_goal_encoders'] = approach
            log['approach_settling_command'] = settling_command
            log['approach_encoders'] = q
            snapshot('approach')
            if any(bus.sync_read('Status', names, normalize=False).values()) or max(abs(q[k]-approach[k]) for k in approach_joints) > 10:
                raise RuntimeError('Approach tracking failed')
        if args.approach_only:
            if args.return_after_approach:
                home = {**start, elbow: min(approach[elbow], read()[elbow])}
                previous = read()
                for _ in range(12):
                    q = read()
                    if any(bus.sync_read('Status', names, normalize=False).values()):
                        raise RuntimeError('Servo fault returning to pickup home')
                    if max(abs(q[k]-home[k]) for k in names) <= 8:
                        break
                    previous = {k: int(np.clip(previous[k]+np.clip(home[k]-previous[k],-12,12),
                                              q[k]-24,q[k]+24)) for k in names}
                    write_positions(previous)
                    time.sleep(.16)
                snapshot('home')
            log['return_encoders'] = read()
            return
        for _ in range(45 if args.open_counts or args.close_counts > 200 else 20):
            q = read()
            if any(bus.sync_read('Status',names,normalize=False).values()):
                raise RuntimeError('Servo fault in closure')
            if any(abs(q[k]-approach[k]) > 15 for k in names if k != jaw):
                raise RuntimeError('Arm shifted during closure')
            if q[jaw] <= close_goal+6 or abs(bus.read('Present_Current',jaw,normalize=False)) > 20:
                break
            closed[jaw] = max(close_goal,q[jaw]-18)
            send_goal({jaw: closed[jaw]})
            time.sleep(.12)
        if not args.settle_grasp:
            snapshot('closed')
        grip = read()
        closed[jaw] = max(cal.range_min+25, min(grip[jaw],closed[jaw])-7)
        if args.settle_grasp:
            send_goal({jaw: closed[jaw]})
            for _ in range(4):
                time.sleep(.12)
                if any(bus.sync_read('Status', names, normalize=False).values()):
                    raise RuntimeError('Servo fault while settling the grasp')
                if abs(bus.read('Present_Current', jaw, normalize=False)) > 30:
                    raise RuntimeError('Jaw current exceeded the grasp hold limit')
            snapshot('closed')
            grip = read()
            log['jaw_current_at_close'] = bus.read('Present_Current', jaw, normalize=False)
        goal = {**grip,jaw:closed[jaw]}
        for i in range(16 + args.extra_lift_steps):
            q = read()
            if any(bus.sync_read('Status',names,normalize=False).values()):
                raise RuntimeError('Servo fault in lift')
            if abs(bus.read('Present_Current',jaw,normalize=False)) > 30:
                raise RuntimeError('Jaw current in lift')
            if any(abs(q[k]-start[k]) > (lift_travel+12 if k in (shoulder, wrist) else 90)
                   for k in names if k != jaw):
                raise RuntimeError('Arm exceeded the lift trial workspace')
            gentle = args.settle_grasp and i < 4
            for k,delta in lifted_direction(q, height=.001 if gentle else .002).items():
                cal_k = robot.calibration[k]
                goal[k] = int(np.clip(goal[k]+delta, max(cal_k.range_min,q[k]-32,start[k]-lift_travel),
                                      min(cal_k.range_max,q[k]+32,start[k]+lift_travel)))
            write_positions(goal)
            log['trace'].append({'measured':q,'goal':goal.copy()})
            time.sleep(.24 if gentle else .17)
            if args.extra_lift_steps and i == 15:
                snapshot('standard_lift')
        snapshot('lift')
        if args.hold_after_lift:
            log['carry_encoders'] = read()
            log['carry_jaw_goal'] = goal[jaw]
            log['carry_jaw_torque_limit'] = min(torque_limit, 280)
            log['original_jaw_torque_limit'] = torque_limit
            return
        # Return the gripper to its original grasp height, then release the cube.
        command = goal.copy()
        for i in range(22):
            q = read()
            if any(bus.sync_read('Status',names,normalize=False).values()):
                raise RuntimeError('Servo fault on return')
            command = {k: int(np.clip(command[k]+np.clip(start[k]-command[k],-12,12),
                                      q[k]-32, q[k]+32)) for k in names}
            command[jaw] = closed[jaw]
            write_positions(command)
            time.sleep(.125)
        send_goal({jaw: open_goal})
        time.sleep(.4)
        snapshot('released')
        log['return_encoders'] = read()
    except Exception as exc:
        log['error'] = str(exc)
    finally:
        for c in camera:
            c.release()
        env.close()
        try:
            if active and bus.is_connected:
                if args.keep_arm_powered:
                    torque = bus.sync_read('Torque_Enable', normalize=False)
                    log['arm_hold_verified'] = (
                        all(torque[k] == 1 for k in names)
                        and not any(torque[k] for k in robot.base_motors)
                    )
                else:
                    bus.sync_write('Torque_Enable',dict.fromkeys(names,0),normalize=False)
                    log['torque_off'] = not any(bus.sync_read('Torque_Enable',normalize=False).values())
                if torque_limit is not None and 'carry_encoders' not in log:
                    bus.write('Torque_Limit',jaw,torque_limit,normalize=False)
        finally:
            if bus.is_connected:
                bus.disconnect(disable_torque=False)
            path = out/f'ik_grasp_{run}.json'
            path.write_text(json.dumps(log,indent=2))
            power_verified = log.get('arm_hold_verified' if args.keep_arm_powered else 'torque_off')
            print(path, list(log['frames']), log.get('error'), power_verified)


if __name__ == '__main__':
    main()
