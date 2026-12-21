"""Use idle CPU slots only for sealed first-seed inputs. Workers share the normal lock files."""
import sys,fcntl,cv2,torch
from experiments.v3t_stream import DATA,run,ORDER,family

def worker(slot,n):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.03)
    group=[('anchor',0),('selective',11),('pool',11),('force',11),('noedge',11),('open',11)]
    for s,a,k in [(s,a,k) for a,k in group for s in ORDER][slot::n]:
        if (DATA.parent/'log/learn.exit').exists():break
        if a!='anchor' and not (DATA/f'fit/{family(a)}_{k}/receipt.csv').exists():continue
        d=DATA/f'maps/{s}/{a}_{k}'
        with open(DATA/f'locks/{s}_{a}_{k}','a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if not d.exists():run(s,a,k)
if __name__=='__main__':worker(*map(int,sys.argv[1:]))
