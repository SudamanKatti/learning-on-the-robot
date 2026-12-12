"""Run the public front-RGB SO-101 ACT checkpoint as a read-only preview."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy

from box_policy.pickup.real_joint_plan import ARM_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ('checkpoint','image','raw_encoders','calibration','output'):
        parser.add_argument(path,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = PreTrainedConfig.from_pretrained(args.checkpoint, local_files_only=True)
    cfg.device = 'cpu'
    cfg.pretrained_backbone_weights = None
    policy = ACTPolicy.from_pretrained(args.checkpoint, config=cfg, local_files_only=True, strict=True)
    norm = load_file(args.checkpoint / 'policy_preprocessor_step_3_normalizer_processor.safetensors')
    unnorm = load_file(args.checkpoint / 'policy_postprocessor_step_0_unnormalizer_processor.safetensors')
    q = json.loads(args.raw_encoders.read_text())
    cal = json.loads(args.calibration.read_text())
    image = cv2.imread(str(args.image))
    if image is None or image.shape[:2] != (480,640):
        raise ValueError('Expected a calibrated front RGB image')
    cam = torch.from_numpy(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)).permute(2,0,1).float()/255
    cam_key = 'observation.images.front'
    state_key = 'observation.state'
    cam = ((cam-norm[cam_key+'.mean'])/norm[cam_key+'.std'].clamp_min(1e-8))[None]
    # Check both existing LeRobot coordinate conventions. The checkpoint
    # metadata does not prove that either calibration matches our arm.
    reports = {}
    for mode in ('degree','normalized'):
        state = []
        for key in ARM_NAMES:
            lo,hi=cal[key]['range_min'],cal[key]['range_max']
            raw=q[key]
            if key == 'arm_gripper':
                state.append((raw-lo)*100/(hi-lo))
            elif mode == 'degree':
                state.append((raw-(lo+hi)/2)*360/4095)
            else:
                state.append(200*(raw-lo)/(hi-lo)-100)
        raw_state = torch.tensor(state,dtype=torch.float32)
        norm_state = (raw_state-norm[state_key+'.mean'])/norm[state_key+'.std'].clamp_min(1e-8)
        with torch.inference_mode():
            points = policy.predict_action_chunk({state_key:norm_state[None],cam_key:cam})[0]
            points = points*unnorm['action.std']+unnorm['action.mean']
        learned_min, learned_max = norm[state_key+'.min'], norm[state_key+'.max']
        outside = (raw_state < learned_min) | (raw_state > learned_max)
        reports[mode] = {'state':state,'first_action':points[0].tolist(),
                         'outside_training_coordinate_range':[
                             ARM_NAMES[i] for i,x in enumerate(outside) if bool(x)],
                         'first_action_delta':(points[0]-raw_state).tolist(),
                         'actions':points.tolist()}
    result = {'checkpoint':str(args.checkpoint),'frames_used':[str(args.image)],
              'physical_motor_commands_sent':False,'compatible_action_mapping_verified':False,
              'conventions':reports}
    args.output.write_text(json.dumps(result,indent=2))
    print({k:{a:b for a,b in v.items() if a!='actions'} for k,v in reports.items()})


if __name__ == '__main__':
    main()
