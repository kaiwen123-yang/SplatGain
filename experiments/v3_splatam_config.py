"""SplaTAM da6bbcd TUM protocol wrapper. Specify RGBD path and local save folder."""
import os
import runpy
import numpy as np

if not hasattr(np, 'unicode_'):
    # Dataset parser still refers to the NumPy 1.x spelling.
    np.unicode_ = np.str_

config = runpy.run_path('configs/tum/splatam.py')['config']
config.update(use_wandb=False, workdir=os.environ['OUT'], run_name='desk_'+os.environ['ARM'],
              save_checkpoints=True, checkpoint_interval=100)
config['data'].update(basedir=os.environ['TUM'], num_frames=int(os.getenv('FRAMES', '-1')))
if os.getenv('GT') == '1':
    config['tracking']['use_gt_poses'] = True
if os.getenv('SENSOR_YAML'):
    config['data']['gradslam_data_cfg'] = os.environ['SENSOR_YAML']
if os.getenv('RESUME'):
    config.update(load_checkpoint=True, checkpoint_time_idx=int(os.environ['RESUME']))
