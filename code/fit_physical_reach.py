"""Fit a local image servo from camera-scored real motor transitions.

A one-axis fit may propose pan corrections in preview. It cannot infer
vertical or depth motion from pan-only trials.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    trials = json.loads(args.samples.read_text())['trials']
    motions = []
    errors = []
    for row in trials:
        before, after = row['before'], row['after']
        motion = after['encoder_counts']['arm_shoulder_pan'] - before['encoder_counts']['arm_shoulder_pan']
        error = before['cube_tag_center_px'][0] - before['fingertip_px'][0]
        next_error = after['cube_tag_center_px'][0] - after['fingertip_px'][0]
        if motion:
            motions.append(motion)
            errors.append(error - next_error)
    if not any(x < 0 for x in motions) or not any(x > 0 for x in motions):
        raise ValueError('Need physical samples in both pan directions')
    motion = np.asarray(motions, dtype=float)
    pixels = np.asarray(errors, dtype=float)
    gain = float(motion @ pixels / (motion @ motion))
    cross_check = [
        float(abs(pixels[i] - motion[i] * (motion[np.arange(len(motion)) != i] @
                    pixels[np.arange(len(motion)) != i]) /
                    np.square(motion[np.arange(len(motion)) != i]).sum()))
        for i in range(len(motion))
    ]
    if abs(gain) < .1 or max(cross_check) > 8:
        raise ValueError('Measured pan response is too small or inconsistent')
    last = trials[-1]['before']
    error = last['cube_tag_center_px'][0] - last['fingertip_px'][0]
    cap = int(min(abs(motion)))
    report = {
        'real_transitions': len(motions), 'pan_gain_px_per_count': gain,
        'leave_one_out_prediction_error_px': cross_check,
        'reference_horizontal_error_px': error,
        'preview_pan_delta_counts': int(round(np.clip(error / gain, -cap, cap))),
        'calibrated_axes': ['horizontal'], 'motor_commands_sent': False,
        'full_pickup_trained': False,
    }
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
