"""Post-revision sensor-only correction and reversible-source arbitration.

revision is [N,12] in the order of packet['ids']. Distances are in world
metres and colours are linear differences on the stored [0,1] RGB scale.
The supplied center ALREADY includes the relative camera correction.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from .v3_learn import camera_delta, composite, edit, inputs
from .v3b_learn import Decision, choose, cost, hypotheses, support, witness
from .v3h_learn import TRAIN, JointOperator, history, load as load_v3h, solve, system


ARMS = ('joint', 'diag', 'no_source', 'no_revision', 'wrong_source', 'plain')


@dataclass
class RevisionDecision(Decision):
    reliability: torch.Tensor
    revoke: torch.Tensor
    undo_gain: torch.Tensor
    proposed_delta: torch.Tensor
    trust_logit: torch.Tensor


def source_delta(revision):
    """The exact center/RGB inverse within the v3 edit coordinates."""
    return torch.cat((revision[:, 3:6]/.006, revision.new_zeros(len(revision), 7),
                      revision[:, 6:9]/.1), 1)


def encode_source(x, revision, variant):
    if variant not in ARMS:
        raise ValueError('unknown source intervention')
    p = x['p']
    if revision is None:
        revision = p.new_zeros(len(p), 12)
    if revision.shape != (len(p), 12) or revision.device != p.device or revision.dtype != p.dtype:
        raise ValueError('need one [xyz shift, undo xyz/rgb, reversible, revised, fraction] row per site')
    undo = source_delta(revision)
    valid = revision[:, 9] > .5
    moved = revision[:, 10] > .5
    if variant == 'no_source':
        valid = torch.zeros_like(valid)
    if variant == 'no_revision':
        moved = torch.zeros_like(moved)
    R = x['cur']['T'][:3, :3]
    shift = (revision[:, :3] @ R)/.01
    difference = torch.cat(((revision[:, 3:6] @ R)/.01, revision[:, 6:9]/.1), 1)
    fraction = revision[:, 11:12].clamp(0., 1.)
    restored = edit(p, undo)
    evidence = []
    for v in (x['cur'], x['old']):
        gain = cost(composite(p, v)[0], v)-cost(composite(restored, v)[0], v)
        evidence.append(torch.stack((torch.asinh(.5*gain), support(v).float()), 1))
    features = torch.cat((difference.asinh(), (difference/fraction.clamp_min(.01)).asinh(),
                          fraction, *evidence), 1)*valid[:, None]
    if variant == 'wrong_source':
        # Permute the evidence, never the actual write destination or undo state.
        features = features.roll(len(p)//2, 0)
    data = torch.cat((features, shift.asinh()*moved[:, None], valid[:, None], moved[:, None]), 1)
    return data.clamp(-8., 8.), undo, valid


def arbitrate(raw, undo, valid, trust, estimate, policy, x):
    """A selected inverse overrides wait, pose displacement, split and deletion."""
    live = raw.logits.amax(1)
    delay = raw.prediction[:, 5:10].amax(1)
    keep = trust.sigmoid()
    revoke = valid & (keep < .45) & (estimate > torch.maximum(live, delay)+.10)
    if policy == 'no_undo':
        revoke = torch.zeros_like(revoke)
    target = undo-camera_delta(x, raw.pose)
    hard = F.pad(raw.logits.new_ones(len(undo), 1), (1, 2))
    values = dict(vars(raw))
    values.update(delta=torch.where(revoke[:, None], target, raw.delta),
                  logits=torch.where(revoke[:, None], hard, raw.logits),
                  defer=raw.defer & ~revoke,
                  pending=torch.where(revoke, 1, raw.pending),
                  raw_choice=torch.where(revoke, 1, raw.raw_choice),
                  regret=torch.where(revoke, 0., raw.regret))
    return RevisionDecision(**values, reliability=keep, revoke=revoke, undo_gain=estimate,
                            proposed_delta=raw.delta, trust_logit=trust)


class RevisionOperator(JointOperator):
    def __init__(self, arm='joint', width=768, depth=6, heads=12):
        if arm not in ARMS:
            raise ValueError('unknown training variant')
        super().__init__(arm if arm in ('diag', 'plain') else 'joint', width, depth, heads)
        self.config['arm'] = arm
        self.source = nn.Sequential(nn.Linear(22, 128), nn.SiLU(), nn.Linear(128, width))
        self.credibility = nn.Linear(width, 2)
        self.inverse = nn.Linear(width, 1)
        self.evidence = nn.Linear(3, width)
        for layer in (self.source[-1], self.credibility, self.inverse, self.evidence):
            nn.init.normal_(layer.weight, std=.001)
            nn.init.zeros_(layer.bias)

    def forward(self, x, tokens=1024, route=None, state=None, *, revision=None,
                interaction=None, policy='full', variant=None):
        if state is not None or policy not in ('full', 'no_wait', 'no_pose', 'no_split', 'force_pose', 'no_undo', 'evidence'):
            raise ValueError('unknown state or policy')
        variant = self.config['arm'] if variant is None else variant
        mode = self.mode if interaction is None else interaction
        route = self.route if route is None else route
        if route != 'full':
            raise ValueError('this model uses explicit history')
        x = history(x, route)
        n = len(x['p'])
        extra = tokens-5*n
        if n < 5 or not 1 <= extra <= 5:
            raise ValueError('wrong token count')
        with torch.no_grad():
            data, cam, nbr, bias, _, _ = inputs(x, 'full')
            axis, terms = system(x, True)
            source, undo, valid = encode_source(x, revision, variant)
        def group(t):
            return t[:n*5].reshape(n, 5, -1).mean(1)
        def precision():
            return torch.autocast(data.device.type, enabled=data.is_cuda, dtype=torch.bfloat16)
        half = len(self.blocks)//2
        with precision():
            h = self.embedding(data)+self.types[None, :5]+self.source(source)[:, None]
            c = self.embedding(cam)+self.types[5]
            h = torch.cat((h.flatten(0, 1), c.expand(extra, -1)))
            for block in self.blocks[:half]:
                h = block(h, nbr, bias)
            y = self.middle(h)
            site = self.site(group(y)).float()
            trust, prior = self.credibility(group(y)).float().unbind(1)
            camera = self.camera(y[n*5:].mean(0)).float()
        # A disputed contribution lowers its row confidence and increases
        # damping against dragging the old surface toward the latest source.
        trust_bias = valid*(2.*trust.sigmoid()-1.)
        site = site+torch.stack((trust_bias, -trust_bias, -.5*trust_bias), 1)
        pose, local, score, prob, value = solve(terms, site, camera, mode)
        pose = .003*(pose/.003).tanh()
        local = (local/.006).tanh()
        msg = torch.cat((torch.stack((score, prob, local), 1), (pose/.003).expand(n, -1)), 1)
        feedback = torch.stack((trust_bias, prior.tanh()*valid, local*trust_bias), 1)
        with precision():
            f = self.feedback(msg)+self.evidence(feedback)
            h = h + torch.cat((f.repeat_interleave(5, dim=0), f.mean(0).expand(extra, -1)))
            for block in self.blocks[half:]:
                h = block(h, nbr, bias)
            features = group(self.norm(h))
            out = self.local(features).float()
            correction = self.inverse(features).float().squeeze(-1)
        estimate = 2.*(prior+correction)
        delta = out[:, :13].tanh() + F.pad(axis*local[:, None], (0, 10))
        with torch.no_grad():
            p, q, r = hypotheses(x, delta, pose)
            now = witness(p, q, r, x['cur'])
            old = witness(p, q, r, x['old'])
            seen = torch.stack((support(x['cur']), support(x['old'])), 1)
            observed = torch.stack((now, old), 1)
            avg = (now+.5*old)/(seen[:, 0].float()+.5*seen[:, 1]).clamp_min(.5)[:, None]
        shift, wait, risk = out[:, 13:].chunk(3, -1)
        born = x['meta'][:, 0]
        zero = torch.zeros_like(born)
        structural = torch.stack((zero, born, 1.-born, zero, 1.-born), 1)
        forecast = (.35*avg + shift + score[:, None]*structural).clamp(-50., 50.)
        pred = torch.cat((forecast, wait.clamp(-40., 40.), F.softplus(risk-1.)), 1)
        logits, defer, pending, regret, gain, used_pose, action = choose(
            pred, observed, seen, x['meta'], pose, 'full' if policy == 'no_undo' else policy)
        raw = Decision(delta, logits, used_pose, -pose.new_ones(()), forecast, value, None,
                       defer, pending, regret, gain, action, pred, pose, observed, seen)
        if policy == 'evidence':
            # The original proposal score includes a 0.35 immediate witness.
            # Add the same term to the inverse, using both measured views.
            now_z, now_ok, old_z, old_ok = source[:, 13:17].unbind(1)
            gain = 2.*(now_z.sinh()+.5*old_z.sinh())/(now_ok+.5*old_ok).clamp_min(.5)
            estimate = (estimate+.35*gain).clamp(-50., 50.)
            trust = trust-.35*torch.asinh(.5*gain)
        return arbitrate(raw, undo, valid, trust, estimate, policy, x)


def load(path, device='cuda'):
    data = torch.load(Path(path), map_location='cpu', weights_only=True, mmap=True)
    if data.get('format') == 'v3h-block-v1':
        return load_v3h(path, device)
    if (data.get('format') != 'v3i-revise-v1' or data.get('complete') is not True
            or data['scenes'] != list(TRAIN) or data['network']['arm'] != data['arm']
            or data['route'] != 'full' or data['tokens'] != 1024):
        raise ValueError('invalid revision model')
    net = RevisionOperator(**data['network'])
    net.load_state_dict(data['model'], strict=True)
    net.label, net.seed = data['arm'], data['seed']
    return net.to(device).eval(), data['route'], data['tokens']
