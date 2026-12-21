"""Use free CPU during fitting for immutable, short developmental writes. Share the normal lock names."""
import os,time,sys,torch,cv2,fcntl
from experiments.v3u_stream import run,DATA,SEEDS,ARMS
from experiments.v3r_report import DEV

def worker():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.03)
    log=DATA.parent/'log'
    jobs=[(s,a,k) for k in SEEDS for a in ARMS for s in DEV]
    while not (log/'learn.exit').exists() and jobs:
        pending=[]
        started=False
        for s,a,k in jobs:
            if (log/'learn.exit').exists():return
            d=DATA/f'maps/{s}/{a}_{k}'
            if (d/'done.json').is_file():continue
            if not (DATA/f'fit/{a}_{k}/receipt.csv').is_file():
                pending.append((s,a,k))
                continue
            with open(DATA/f'locks/{s}_{a}_{k}','a') as h:
                try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if not d.exists():
                    started=True
                    run(s,a,k)
        jobs=pending
        if not started:time.sleep(4)

if __name__=='__main__':worker()
