"""Observe hardware readiness and save synchronized frames and encoder snapshots."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from lerobot.robots.lekiwi import LeKiwi, LeKiwiConfig

from box_policy.pickup.dual_tag_tracking import detect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--duration', type=float, default=900)
    parser.add_argument('--interval', type=float, default=15)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    intrinsics = yaml.safe_load((root / 'assignment4/config/camera_intrinsics.yaml').read_text())
    matrix = np.array(intrinsics['camera_matrix']['data']).reshape(3, 3)
    distortion = np.array(intrinsics['distortion_coefficients']['data'])
    robot = LeKiwi(LeKiwiConfig(
        port='/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E114254-if00',
        id='my_lekiwi', cameras={}, use_degrees=True))
    bus = robot.bus

    def blocked(*args, **kwargs):
        raise RuntimeError('Observation-only process forbids motor writes')

    bus.write = blocked
    bus.sync_write = blocked
    bus.enable_torque = blocked
    bus.disable_torque = blocked
    calibration = robot.calibration
    deadline = time.monotonic() + args.duration
    sample = 0
    with (args.output / 'observations.jsonl').open('a') as log:
        while time.monotonic() < deadline:
            begun = time.monotonic()
            row = {'sample': sample, 'wall_time': time.time(), 'motor_commands_sent': False}
            camera = cv2.VideoCapture('/dev/video0', cv2.CAP_V4L2)
            try:
                camera.set(3, 640)
                camera.set(4, 480)
                bus.connect()
                row['calibration_matches'] = bool(bus.is_calibrated)
                for _ in range(6):
                    ok, frame = camera.read()
                q = bus.sync_read('Present_Position', robot.arm_motors, normalize=False)
                torque = bus.sync_read('Torque_Enable', normalize=False)
                row.update(raw_encoders=q, torque=torque, out_of_range=[
                    k for k,v in q.items() if not calibration[k].range_min <= v <= calibration[k].range_max])
                if ok and frame.shape[:2] == (480, 640):
                    row['camera_tags'] = detect(frame, matrix, distortion)
                    row['frame'] = f'{sample:04d}.jpg'
                    cv2.imwrite(str(args.output / row['frame']), frame)
                else:
                    row['camera_error'] = 'No calibrated-resolution frame'
                row['ready_for_visual_check'] = (
                    row['calibration_matches'] and not row['out_of_range'] and
                    not any(torque.values()) and 'cube' in row.get('camera_tags', {}))
            except Exception as exc:
                row['error'] = str(exc)
            finally:
                if bus.is_connected:
                    bus.disconnect(disable_torque=False)
                camera.release()
            log.write(json.dumps(row) + '\n')
            log.flush()
            sample += 1
            time.sleep(max(0., min(deadline, begun + args.interval) - time.monotonic()))


if __name__ == '__main__':
    main()
