"""Six finite-gradient tests on the first completed training states. No optimizer, no output weights."""
import torch
from experiments.v3u_pack import read,SPEC,BANK,signature,load_one
from experiments.v3u_train import init,ARMS,BS,learn,scores
if __name__=='__main__':
    torch.set_num_threads(1)
    sig=signature()
    rows=[r for r in read(SPEC) if r['role']=='fit' and (BANK/r['scene']/(r['index']+'.pt')).is_file()][:BS]
    assert len(rows)==BS
    obj=[load_one(r,sig) for r in rows]
    x={name:torch.stack([q['inputs'][name] for q in obj]).cuda() for name in obj[0]['inputs']}
    y=torch.stack([q['labels'][:2] for q in obj]).float().cuda()
    for arm in ARMS:
        net,_=init(arm,11)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=net(x)
        loss=learn(pred,y[:,int(arm=='isolated')],x['eligible'],arm)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        assert scores(pred,arm).isfinite().all()
        print(arm,sum(p.numel() for p in net.parameters()),float(loss.detach()),float(grad),flush=True)
        del net,pred,loss
