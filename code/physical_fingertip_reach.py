"""Attended physical reach refinement using repeated fingertip observations."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig

from box_policy.pickup.fingertip_silhouette import locate_consensus
from box_policy.pickup.reach_bandit import ReachBandit
from box_policy.pickup.real_joint_plan import ARM_NAMES, plan_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', required=True)
    parser.add_argument('--layout', type=Path)
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[1] / 'runs/pickup/real'
    initial = json.loads((output / 'bare_tip_reach_batch.json').read_text())['steps'][-1]
    prior, seed = initial, np.asarray(initial['tip'])
    for path in sorted(output.glob('physical_fingertip_reach_*.json'), reverse=True):
        previous_run = json.loads(path.read_text())
        if previous_run.get('torque_off') and previous_run['steps']:
            prior = previous_run['steps'][-1]
            seed = np.asarray(prior['tip_px'])
            break
    lift_first = False
    if args.layout:
        layout = json.loads(args.layout.read_text())
        prior = {'after': layout['encoders']}
        seed = np.asarray(layout['fingertip_px'])
        goal = np.asarray(layout['pregrasp_px'])
        lift_first = bool(layout.get('lift_first', False))
        reference_name = layout['reference_frame']
        x0, y0, x1, y1 = layout['cube_crop']
    else:
        goal = np.array([444., 363.])
        reference_name = 'reach_goal_refresh.jpg'
        x0, y0, x1, y1 = 398, 380, 504, 423
    reference = cv2.imread(str(output / reference_name), 0)
    if reference is None:
        raise ValueError('Missing layout reference frame')
    cube_reference = reference[y0:y1, x0:x1]
    # Match the shaft above the fingertip when a floor cable joins its silhouette.
    sx, sy = np.rint(seed).astype(int)
    shaft = reference[sy-76:sy-28, sx-36:sx+36] if args.layout else None

    def shaft_tip(gray, seed_xy):
        if shaft is None:
            raise ValueError('No verified fingertip template')
        x, y = np.rint(seed_xy).astype(int)
        left, top = max(0, x-63), max(0, y-100)
        roi = gray[top:y-4, left:x+63]
        if any(a < b for a,b in zip(roi.shape, shaft.shape)):
            raise ValueError('Fingertip template is out of view')
        corr = cv2.matchTemplate(roi, shaft, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (u,v) = cv2.minMaxLoc(corr)
        corr[max(0,v-8):v+9,max(0,u-8):u+9] = -1
        if peak < .85 or peak-float(corr.max()) < .04:
            raise ValueError('Ambiguous fingertip template')
        return np.array([left+u+36, top+v+76])

    learner = ReachBandit(output / 'attended_reach_action_values.json')
    vertical_learner = ReachBandit(output / 'physical_vertical_action_values.json')
    robot = LeKiwi(LeKiwiConfig(
        port='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E114254-if00',
        id='my_lekiwi', cameras={}, use_degrees=True))
    bus = robot.bus
    names = list(ARM_NAMES)
    camera = cv2.VideoCapture('/dev/video0', cv2.CAP_V4L2)
    camera.set(3, 640)
    camera.set(4, 480)
    active = False
    steps = []
    run = str(time.time_ns())
    report = {'steps': steps, 'pickup_verified': False}

    def observe(label, seed_xy):
        points = []
        for _ in range(12):
            ok, frame = camera.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if label == 'start':
                region = gray[max(0,y0-7):y1+7, max(0,x0-7):x1+7]
                values = cv2.matchTemplate(region, cube_reference, cv2.TM_CCOEFF_NORMED)
                if float(values.max()) < .70:
                    raise RuntimeError('Cube changed position; refresh the camera goal')
            try:
                point = locate_consensus(gray, seed_xy)
            except ValueError:
                try:
                    point = shaft_tip(gray, seed_xy)
                except ValueError:
                    continue
            points.append(point)
            if len(points) >= 3:
                cv2.imwrite(str(output / f'fingertip_reach_{run}_{label}.jpg'), frame)
                return np.median(points, axis=0)
        raise RuntimeError('Fingertip lost across all recovery frames')

    try:
        bus.connect()
        if not bus.is_calibrated or any(bus.sync_read('Torque_Enable', normalize=False).values()):
            raise RuntimeError('Unexpected calibration or torque')
        if any(bus.sync_read('Operating_Mode', names, normalize=False).values()):
            raise RuntimeError('Expected position mode')
        start = bus.sync_read('Present_Position', names, normalize=False)
        if max(abs(start[k]-prior['after'][k]) for k in names) > 30:
            raise RuntimeError('Arm left last observed neighborhood')
        if bus.read('Present_Position', 'arm_gripper') < 70:
            raise RuntimeError('Jaw no longer open')
        calibration = {k: {'range_min': robot.calibration[k].range_min,
                           'range_max': robot.calibration[k].range_max} for k in names}
        last = plan_step(start, start, start, calibration)
        tip = observe('start', seed)
        report['initial_tip_px'] = tip.tolist()
        bus.sync_write('Goal_Position', start, normalize=False)
        active = True
        bus.sync_write('Torque_Enable', dict.fromkeys(names, 1), normalize=False)
        time.sleep(.25)
        for index in range(20):
            measured = bus.sync_read('Present_Position', names, normalize=False)
            if any(bus.sync_read('Status', names, normalize=False).values()):
                raise RuntimeError('Servo fault')
            if max(abs(measured[k]-start[k]) for k in names) > 55:
                break
            error = np.linalg.norm(goal-tip)
            if (not lift_first and tip[1] > goal[1]+2) or error < 7:
                break
            desired = measured.copy()
            if lift_first and tip[1] > goal[1]+4:
                policy, joint, sign = vertical_learner, 'arm_shoulder_lift', -1
            elif abs(goal[0] - tip[0]) > 8:
                policy, joint = learner, 'arm_shoulder_pan'
                sign = 1 if tip[0] < goal[0] else -1
            elif tip[1] < goal[1]-3:
                policy, joint, sign = vertical_learner, 'arm_shoulder_lift', 1
            else:
                break
            scale = policy.choose(error)
            # Accumulate small increments so a loaded servo can overcome deadband.
            desired[joint] = int(np.clip(last[joint] + sign*scale, measured[joint]-20, measured[joint]+20))
            desired['arm_gripper'] = start['arm_gripper']
            last = plan_step(measured, last, desired, calibration, max_step=20, tracking_window=24)
            bus.sync_write('Goal_Position', last, normalize=False)
            time.sleep(.3)
            new_tip = observe(f'{index:02d}', tip)
            following = bus.sync_read('Present_Position', names, normalize=False)
            reward = float(error-np.linalg.norm(goal-new_tip))
            steps.append({'action': last, 'before': measured, 'after': following,
                          'tip_px': new_tip.tolist(), 'reward_px': reward})
            if abs(following[joint]-measured[joint]) >= 2:
                policy.learn(float(error), scale, reward)
            if reward < -6:
                break
            tip = new_tip
    except Exception as exc:
        report['error'] = str(exc)
    finally:
        camera.release()
        try:
            if active and bus.is_connected:
                bus.sync_write('Torque_Enable', dict.fromkeys(names, 0), normalize=False)
                report['torque_off'] = not any(bus.sync_read('Torque_Enable', normalize=False).values())
        finally:
            if bus.is_connected:
                bus.disconnect(disable_torque=False)
            path = output / f'physical_fingertip_reach_{run}.json'
            path.write_text(json.dumps(report, indent=2))
            print(path, {k: v for k, v in report.items() if k != 'steps'})
            print('Rewards:', [round(x['reward_px'], 2) for x in steps])


if __name__ == '__main__':
    main()
