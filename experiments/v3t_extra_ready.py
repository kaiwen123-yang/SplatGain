"""Claim remaining first-room streams only, with the very same per-job lock."""
import sys,cv2,torch,fcntl
from experiments.v3t_guarded import DATA,run

def launch(key):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.03)
    # The original queue prioritizes long sequences.
    a='guarded' if key<4 else 'guardpool'
    s=['1_room','1_xyz','1_desk','1_desk2'][key%4]
    with (DATA/f'locks/{s}_{a}_47').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if not (DATA/f'maps/{s}/{a}_47').exists():run(s,a,47)
if __name__=='__main__':launch(int(sys.argv[1]))
