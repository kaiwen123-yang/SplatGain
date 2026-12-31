"""Non-pickle inference tensors for the public TUM-only model."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch


def load_weights(model, path, digest):
    path = Path(path)
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1<<20), b""):
            h.update(block)
        if h.hexdigest() != digest:
            raise ValueError("model checksum mismatch")
        stream.seek(0)
        state = {}
        expected = model.state_dict()
        with np.load(stream,allow_pickle=False) as f:
            if len(f.files)!=len(expected) or set(f.files)!=set(expected):
                raise ValueError("unexpected tensor set")
            for k,p in expected.items():
                value=f[k]
                if value.shape!=tuple(p.shape) or value.dtype!=np.float32 or not np.isfinite(value).all():
                    raise ValueError("bad parameter "+k)
                state[k]=torch.from_numpy(value)
    model.load_state_dict(state,strict=True,assign=True)
    return model
