"""Re-render immutable v3m, v3n and GOFusion controls, reject different inputs or map identities."""
import os,sys,torch,cv2,lpips
from pathlib import Path
from experiments.v3l_score import evaluate
from experiments.v3l_external import SCENES,read


def metric():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cudnn.enabled=False
    return lpips.LPIPS(net='squeeze',version='0.1',verbose=False).cuda().eval()


def controls(s):
    model=metric()
    for arm,k in [('go',0)]+[(a,k) for a in ('dual','joint') for k in (11,29,47)]:
        old=Path(os.environ['PRIOR' if arm=='joint' else 'PREV'])/'run'
        source=old/'external'/s if arm=='go' else old/'maps'/s/f'{arm}_{k}'
        out=Path('scores')/s/f'{arm}_{k}'
        out.mkdir(exist_ok=True,parents=True)
        if not (out/'summary.csv').exists():evaluate(s,arm,k,source,out,model,save_views=k in (0,11))
        row,=read(out/'summary.csv')
        ref,=read(old/'scores'/s/f'{arm}_{k}/summary.csv')
        if any(row[q]!=ref[q] for q in ['queries','map_sha','track','planned','missing','writes','valid']):
            raise ValueError('mismatched control')
        # Share only verified identical baseline renderings, never duplicate frames.
        from experiments.v3h_render import digest
        for p in out.glob('*.npz'):
            prev=old/p
            if prev.is_file() and not p.samefile(prev) and digest(p)==digest(prev):
                link=p.with_suffix('.link')
                os.link(prev,link)
                link.replace(p)
        print(s,arm,k,float(row['mae_cm'])-float(ref['mae_cm']),flush=True)


if __name__=='__main__':controls(sys.argv[1])
