"""Evaluate writing-camera evidence once per nominated physical point and gather it back."""
import torch
from .v8_groups import descriptor
from .v8_witness import evidence


def attach(pair, packet, t, k, z, rgb, labels):
    if packet["x"].shape[-1] != 8:
        raise ValueError("expected an unexpanded geometry-only packet")
    parts = []
    for i, g in enumerate(pair):
        ids, inverse = torch.unique(packet["ids"][..., i], return_inverse=True)
        active = g[ids]
        data = evidence(active, t, k, z, rgb, labels, count=min(8, len(t)//2), max_rows=1536)
        parts.append(descriptor(active, data)[inverse])
    packet["x"] = torch.cat([*parts, packet["x"]], -1)
    return packet
