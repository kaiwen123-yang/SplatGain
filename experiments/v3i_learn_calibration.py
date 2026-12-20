"""Post-hoc diagnostic of sealed retention probabilities and source inverses."""
from argparse import ArgumentParser
from pathlib import Path
import torch

from experiments.v3h_learn_report import save
from experiments.v3i_learn_infer import packets
from splatgain.v3_learn import composite
from splatgain.v3b_learn import cost, support


def actions(plan):
    logits = plan['logits']
    choice = logits.argmax(1)
    splits = torch.where(choice==3)[0]
    if len(splits)>16:
        margin = logits[splits, 3]-logits[splits, :3].amax(1)
        choice[splits[margin.argsort(descending=True, stable=True)[16:]]] = 1
    return choice


def compare(x, rev, future, baseline, plan):
    """A diagnostic on a single site at a time. Other interactions stay frozen."""
    p = x['p']
    original = p.clone()
    original[:, :3] += rev[:, 3:6]
    original[:, 16:] += rev[:, 6:9]
    choice = actions(baseline)
    costs, measured = [], []
    for v in future:
        keep = cost(composite(p, v)[0], v)
        undo = cost(composite(original, v)[0], v)
        losses = torch.stack([keep]+[cost(composite(baseline['points'], v, op)[0], v)
                                     for op in ('edit','drop','split')], 1)
        deployed = losses.gather(1, choice[:, None]).flatten()
        costs.append(torch.stack((keep-undo, deployed-undo), 1))
        measured.append(support(v))
    seen = torch.stack(measured)
    values = (torch.stack(costs)*seen[..., None]).sum(0)/seen.sum(0).clamp_min(1)[:, None]
    eligible = seen.any(0) & rev[:, 9].bool()
    selected = plan['revoke']
    if (not torch.equal(plan['points'][~selected], baseline['points'][~selected])
            or not torch.equal(plan['logits'].argmax(1)[~selected], baseline['logits'].argmax(1)[~selected])
            or (selected & ~rev[:, 9].bool()).any()):
        raise ValueError('non-revoked proposals or identities changed')
    a, b = values[eligible].unbind(1)
    chosen = selected[eligible]
    trust = plan['trust'][eligible]
    target = torch.sigmoid(-a/.75)
    return dict(eligible=len(a), mse_sum=float((trust-target).double().square().sum()),
                flat_sum=float((.5-target).double().square().sum()),
                proposed=int(selected.sum()), seen=int(chosen.sum()),
                profitable=int((a>.1).sum()), captured=int(((a>.1)&chosen).sum()),
                profitable_vs_deployed=int((b>.1).sum()),
                better=int((b[chosen]>.1).sum()), worse=int((b[chosen]<-.1).sum()),
                vs_fusion=float(a[chosen].double().sum()), vs_deployed=float(b[chosen].double().sum()),
                quota_changes=int(((actions(plan)!=choice)&~selected).sum()))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    inputs = packets(a.dev, a.sources)
    summary = []
    for seed in (11,29,47):
        def read(name):
            return torch.load(a.decisions/f'{name}_{seed}.pt', weights_only=True, map_location='cpu')
        base = read('joint_no_undo')
        for arm in ('joint_full', 'joint'):
            receipt = read(arm)
            if base['model_sha'] != receipt['model_sha'] or set(receipt['decisions']) != set(inputs):
                raise ValueError('unpaired interventions')
            for scene in ('desk','xyz'):
                labels = torch.load(a.sources/f'{scene}_witness.pt', weights_only=True, map_location='cpu')
                for mm in (0,15,40):
                    windows = []
                    for i in sorted(labels):
                        k = scene, i, mm
                        x = inputs[k]
                        windows.append(compare(x['x'], x['revision'], labels[i],
                                               base['decisions'][k], receipt['decisions'][k]))
                    fields = {name:sum(r[name] for r in windows) for name in windows[0]}
                    summary.append(dict(arm=arm, scene=scene, seed=seed, magnitude_mm=mm, **fields))
    for arm in ('joint_full','joint'):
        for mm in (0,15,40):
            subset = [r for r in summary if r['arm']==arm and r['magnitude_mm']==mm]
            field = {k:sum(r[k] for r in subset) for k in list(subset[0])[4:]}
            summary.append(dict(arm=arm, scene='pooled', seed='all', magnitude_mm=mm, **field))
    for r in summary:
        r['mse'] = r.pop('mse_sum')/r['eligible']
        r['flat_mse'] = r.pop('flat_sum')/r['eligible']
    a.out.mkdir(exist_ok=True, parents=True)
    save(a.out/'inverse.csv', summary)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for key, default in [('dev','dev.pt'),('sources','sources'),('decisions','decisions'),
                         ('out','results/v3i/learn')]:
        p.add_argument('--'+key, type=Path, default=Path(default))
    run(p.parse_args())
