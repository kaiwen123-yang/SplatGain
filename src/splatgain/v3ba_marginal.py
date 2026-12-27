"""Finite shared camera and local surface decisions with exact block exclusion in log space.

Scores are conditional potentials for one chosen family of hypotheses on a
single sensor packet. Real spatial overlaps are assessed by closing the map.
"""
from dataclasses import dataclass
import torch


@dataclass
class Posterior:
    pose: torch.Tensor
    local: torch.Tensor
    mixed: torch.Tensor
    other_pose: torch.Tensor
    evidence: torch.Tensor
    log_partition: torch.Tensor


def eliminate(logits,prior,mass,*,floor=None):
    """Normalize a tempered product of tile likelihoods and obtain every leave-one-tile pose message.

    Shape is [..., hypotheses, sites, alternatives]. The prior is an unnormalized
    log density. Nonnegative mass sets the effective independent evidence count.
    A site of zero mass contributes no pose evidence, but can still receive it.
    """
    if (logits.ndim<3 or logits.shape[:-2]!=prior.shape or logits.shape[:-3]+logits.shape[-2:-1]!=mass.shape
            or min(logits.shape[-3:])<=0 or not logits.is_floating_point()):
        raise ValueError("shape mismatch for the shared hypothesis model")
    if (not torch.isfinite(prior).all() or not torch.isfinite(mass).all() or (mass<0).any()
            or not torch.isfinite(logits).any(-1).all() or torch.isnan(logits).any() or torch.isposinf(logits).any()):
        raise ValueError("invalid log weights")
    local=torch.log_softmax(logits,dim=-1)
    values=torch.logsumexp(logits,dim=-1)
    if floor is not None:
        # Optional positive amplitude of a pose-independent observation-failure model.
        if not 0.<floor<1.:
            raise ValueError("invalid outlier weight")
        values=torch.logaddexp(values+values.new_tensor(1.-floor).log(),values.new_tensor(floor).log())
    evidence=mass.unsqueeze(-2)*values
    global_value=prior+evidence.sum(-1)
    log_pose=global_value.log_softmax(-1)
    other=(global_value.unsqueeze(-1)-evidence).log_softmax(-2)
    mixed=torch.logsumexp(log_pose[...,None,None]+local,dim=-3)
    return Posterior(log_pose,local,mixed,other,evidence,torch.logsumexp(global_value,dim=-1))


def assemble_actions(posterior):
    """Pose marginal mode, then one feasible action conditional on the shared choice."""
    pose=posterior.pose.argmax(-1)
    L=posterior.local
    idx=pose[...,None,None,None].expand(*L.shape[:-3],1,L.size(-2),L.size(-1))
    joint=L.gather(-3,idx).squeeze(-3)
    return pose,joint.argmax(-1)


def condition(logits,prior,mass,action):
    """Probability of a specified block-configuration after summing out the shared camera."""
    result=eliminate(logits,prior,mass)
    if action.shape!=mass.shape:
        raise ValueError("one action per block required")
    index=action.unsqueeze(-2).expand_as(result.evidence).unsqueeze(-1)
    given=result.local.gather(-1,index).squeeze(-1)
    return torch.logsumexp(result.pose+given.sum(-1),dim=-1)
