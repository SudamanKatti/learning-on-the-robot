"""Score physical lift evidence using a stationary front camera and wrist view."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def locate(before, after, box, search):
    x0, y0, x1, y1 = box
    patch = before[y0:y1,x0:x1]
    left, top, right, bottom = search
    roi = after[top:bottom,left:right]
    if patch.size == 0 or any(a>b for a,b in zip(patch.shape,roi.shape)):
        raise ValueError('Tracking patch exceeds its search region')
    result = cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED)
    _, peak, _, (u,v) = cv2.minMaxLoc(result)
    rest = result.copy()
    rest[max(0,v-9):v+10,max(0,u-9):u+10] = -1
    return (left+u-x0,top+v-y0), float(peak), float(peak-rest.max())


def score_template(front_before, front_lift, front_roi, wrist_closed, wrist_lift, wrist_roi):
    x0,y0,x1,y1 = front_roi
    front_search = (max(0,x0-50),max(0,y0-130),min(front_lift.shape[1],x1+50),
                    min(front_lift.shape[0],y1+30))
    dxdy, confidence, margin = locate(front_before,front_lift,front_roi,front_search)
    x0,y0,x1,y1 = wrist_roi
    wrist_search = (max(0,x0-45),max(0,y0-45),min(wrist_lift.shape[1],x1+45),
                    min(wrist_lift.shape[0],y1+45))
    wrist_delta, wrist_conf, wrist_margin = locate(wrist_closed,wrist_lift,wrist_roi,wrist_search)
    front_confident = confidence >= .78 and margin >= .08
    wrist_confident = wrist_conf >= .75 and wrist_margin >= .06
    verified = front_confident and wrist_confident and dxdy[1] <= -12 and np.linalg.norm(wrist_delta) <= 9
    failed = front_confident and abs(dxdy[1]) < 6
    return dict(front_delta_px=dxdy, front_score=confidence, front_margin=margin,
                wrist_delta_px=wrist_delta, wrist_score=wrist_conf, wrist_margin=wrist_margin,
                lift_verified=bool(verified), outcome='lifted' if verified else 'miss' if failed else 'uncertain',
                reward=1. if verified else -1. if failed else None)


def background_motion_check(before, after, roi, outcome):
    """Look for coherent image translation above the target."""
    cutoff = min(before.shape[0] * 3 // 8, roi[1] - 16)
    if cutoff <= 32 or before.shape[1] <= 48:
        return dict(outcome='uncertain', veto=True, reason='insufficient_background')
    first = before[16:cutoff, 16:-16].astype(np.float32)
    second = after[16:cutoff, 16:-16].astype(np.float32)
    if min(float(first.std()), float(second.std())) < 1.:
        return dict(outcome='uncertain', veto=True, reason='insufficient_background_texture')
    window = cv2.createHanningWindow(first.shape[::-1], cv2.CV_32F)
    shift, response = cv2.phaseCorrelate(first, second, window)
    veto = response >= .25 and np.linalg.norm(shift) > 4
    return dict(shift_px=shift, response=response, veto=bool(veto),
                outcome='uncertain' if veto else outcome)


def score(front_before, front_lift, front_roi, wrist_closed, wrist_lift, wrist_roi):
    result = score_template(front_before, front_lift, front_roi, wrist_closed, wrist_lift, wrist_roi)
    background = background_motion_check(front_before, front_lift, front_roi, result['outcome'])
    candidate = result['lift_verified'] and not background['veto']
    outcome = 'lift_candidate' if candidate else background['outcome']
    return dict(result, background=background, lift_candidate=candidate, lift_verified=False,
                stable_hold_verified=False, outcome=outcome, reward=-1. if outcome == 'miss' else None)


def score_stable_hold(front_before, front_roi, wrist_closed, wrist_roi, samples):
    """Score consecutive calibrated 30 mm lift evidence spanning at least two seconds."""
    if len(samples) < 2:
        return dict(outcome='uncertain', reward=None, stable_hold_verified=False, lift_verified=False)
    clock = np.asarray([[s['front_monotonic_s'], s['wrist_monotonic_s'], s['height_monotonic_s']]
                        for s in samples], dtype=float)
    if (not np.isfinite(clock).all() or np.any(np.ptp(clock, axis=1) > .05)
            or np.any(np.diff(clock, axis=0) <= 0) or np.any(np.diff(clock, axis=0) > .125)):
        return dict(outcome='uncertain', reward=None, stable_hold_verified=False, lift_verified=False,
                    reason='stale, missing, or unsynchronized hold evidence')
    start = None
    latest = None
    duration = 0.
    ever_lifted = False
    for times, sample in zip(clock, samples):
        latest = score(front_before, sample['front'], front_roi, wrist_closed, sample['wrist'], wrist_roi)
        height, error = float(sample['height_m']), float(sample['height_error_m'])
        if not np.isfinite([height, error]).all() or error < 0:
            raise ValueError('Invalid calibrated height or uncertainty')
        if latest['lift_candidate'] and height - error >= .030:
            ever_lifted = True
            start = times if start is None else start
            duration = float(np.min(times - start))
        else:
            start = None
            duration = 0.
    verified = duration >= 2.
    outcome = 'stable_hold' if verified else 'uncertain' if ever_lifted else latest['outcome']
    return dict(latest, outcome=outcome, hold_s=duration, lift_verified=verified,
                stable_hold_verified=verified, reward=1. if verified else -1. if outcome == 'miss' else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--front-roi', type=int, nargs=4, required=True)
    parser.add_argument('--wrist-roi', type=int, nargs=4, required=True)
    parser.add_argument('--hold-evidence', type=Path,
                        help='Calibrated height and synchronized hold frame manifest')
    args = parser.parse_args()
    session = json.loads(args.trial.read_text())
    views = session['frames']

    def frame(phase, camera):
        f = cv2.imread(views[phase][camera],0)
        if f is None:
            raise ValueError('Missing captured camera frame')
        return f

    if args.hold_evidence:
        evidence = json.loads(args.hold_evidence.read_text())
        if evidence['source'] != 'measured_site_survey' or not evidence['measurement_reference'].strip():
            raise ValueError('A measured height calibration reference is required')
        samples = []
        used_images = set()
        for row in evidence['samples']:
            sample = dict(row)
            for camera in ('front', 'wrist'):
                path = (args.hold_evidence.parent / row[f'{camera}_file']).resolve()
                if path in used_images:
                    raise ValueError(f'Hold evidence reuses an image: {path}')
                used_images.add(path)
                sample[camera] = cv2.imread(str(path), 0)
                if sample[camera] is None:
                    raise ValueError(f'Missing hold image: {path}')
            samples.append(sample)
        report = score_stable_hold(frame('before', 0), args.front_roi, frame('closed', 1),
                                   args.wrist_roi, samples)
    else:
        report = score(frame('before',0),frame('lift',0),args.front_roi,
                       frame('closed',1),frame('lift',1),args.wrist_roi)
    args.output.write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == '__main__':
    main()
