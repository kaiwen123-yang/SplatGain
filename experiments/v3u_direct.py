"""From empty maps, reproduce the unchanged geometry baseline first."""
import sys,cv2,torch
from experiments.v3t_stream import DATA,run,ORDER
if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    for s in ORDER[int(sys.argv[1])::int(sys.argv[2])]:
        if not (DATA/f'maps/{s}/anchor_0/done.json').exists():run(s,'anchor',0)
