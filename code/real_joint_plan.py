"""Compile model-independent arm waypoints from measured raw encoder positions.

This module has no motor I/O. A controller can submit one packet at a time,
provided fresh feedback stays near the previous command. The base is parked
and every arm joint appears in every packet.
"""
import numpy as np

ARM_NAMES = (
    'arm_shoulder_pan', 'arm_shoulder_lift', 'arm_elbow_flex',
    'arm_wrist_flex', 'arm_wrist_roll', 'arm_gripper',
)


def plan_step(feedback, previous, target, calibration, max_step=12, tracking_window=20):
    if not 1 <= max_step <= 24 or not 1 <= tracking_window <= 30:
        raise ValueError('Invalid per-tick motion bounds')
    positions = [np.asarray([values[name] for name in ARM_NAMES], dtype=float)
                 for values in (feedback, previous, target)]
    if any(not np.isfinite(q).all() for q in positions):
        raise ValueError('Joint values must be finite')
    measured, command, desired = positions
    lo = np.asarray([calibration[name]['range_min'] for name in ARM_NAMES])
    hi = np.asarray([calibration[name]['range_max'] for name in ARM_NAMES])
    if np.any(measured < lo) or np.any(measured > hi):
        raise ValueError('Present encoder position is outside the live servo interval')
    if np.any(np.abs(measured-command) > tracking_window):
        raise ValueError('Tracking error exceeded the command window')
    if np.any(desired < lo) or np.any(desired > hi):
        raise ValueError('Waypoint requires an out-of-range servo command')
    next_command = measured + np.clip(desired-measured, -max_step, max_step)
    return {name: int(round(val)) for name, val in zip(ARM_NAMES, next_command)}


def open_reach_target(feedback, proposal, calibration):
    """Open before positioning and keep the jaw open through the reach."""
    jaw = 'arm_gripper'
    hi = calibration[jaw]['range_max']
    lo = calibration[jaw]['range_min']
    # Keep a small encoder margin at maximum opening.
    full_open = hi - 4
    open_threshold = round(lo + .97 * (hi-lo))
    if feedback[jaw] < open_threshold:
        return {**feedback, jaw: full_open}, 'open'
    return {**proposal, jaw: full_open}, 'reach'
