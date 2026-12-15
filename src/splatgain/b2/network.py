"""A small attention block. Same equations in PyTorch (fit) and NumPy (deploy)."""
import numpy as np

from .features import WIDTH, HEADS, CHANNELS

# An event contains 48 nodes, with 12 undirected edges for the geometric branch.
# We materialize 48x48 logits for the CPU reference; pair heads only see edges.
MODES = ("mlp", "plain", "interaction")
D = WIDTH // HEADS


def init(seed):
    rng = np.random.default_rng(seed)
    dims = {"in": (CHANNELS, WIDTH), "qkv": (WIDTH, 3*WIDTH),
            "out": (WIDTH, WIDTH), "edge": (3, HEADS), "up": (WIDTH, 2*WIDTH),
            "down": (2*WIDTH, WIDTH), "unary": (WIDTH, 1),
            "pair": (2*WIDTH+3, WIDTH), "joint": (WIDTH, 1)}
    params = {}
    for name, (a, b) in dims.items():
        params[name] = rng.normal(size=(a, b)).astype("f") * np.float32(a**-.5)
        params[name + "_b"] = np.zeros(b, dtype="f")
    return params


def forward(f, edges, attrs, params, mode, xp=np, *, dual=False):
    """Batched tensors BxNx13, BxEx2 and BxEx4. Return m and I, in ray counts."""
    if mode not in MODES:
        raise ValueError("Unknown model")
    train_api = xp is not np
    def linear(x, key):
        return x @ params[key] + params[key + "_b"]

    def norm(x):
        c = x - x.mean(-1, keepdims=True)
        return c / xp.sqrt((c*c).mean(-1, keepdims=True)+1e-5)

    def cat(tensors):
        return xp.cat(tensors, dim=-1) if train_api else np.concatenate(tensors, axis=-1)

    def softmax_zero(s):
        # Include a null key with value zero. Stable even with no eligible neighbors.
        if train_api:
            return xp.softmax(cat([s, xp.zeros_like(s[..., :1])]), dim=-1)[..., :-1]
        m = np.maximum(0., s.max(-1, keepdims=True))
        e = np.exp(s-m)
        return e / (e.sum(-1, keepdims=True)+np.exp(-m))

    h = linear(f, "in")
    b, n = f.shape[:2]
    batch = xp.arange(b)[:, None]
    i, j = edges[..., 0], edges[..., 1]
    if mode != "mlp":
        qkv = linear(norm(h), "qkv").reshape(b, n, 3, HEADS, D)
        q, k, v = (qkv[:, :, t].swapaxes(1, 2) for t in range(3))
        s = q @ k.swapaxes(-1, -2) * D**-.5
        if mode == "plain":
            diagonal = xp.arange(n)
            s[:, :, diagonal, diagonal] = -1e5
        else:
            bias = xp.full_like(s, -1e5).swapaxes(1, 2).swapaxes(2, 3)
            e = attrs[..., :3]
            bias[batch, i, j] = linear(e, "edge") + attrs[..., 3:4]
            bias[batch, j, i] = linear(cat([e[..., :2], -e[..., 2:3]]), "edge") + attrs[..., 3:4]
            s = s + bias.swapaxes(2, 3).swapaxes(1, 2)
        x = (softmax_zero(s) @ v).swapaxes(1, 2).reshape(b, n, WIDTH)
        h = h + linear(x, "out")
    h = h + linear(xp.tanh(linear(norm(h), "up")), "down")
    logits = linear(h, "unary")
    m = logits if dual else logits[..., 0]
    if mode != "interaction":
        return m, m[:, :0]
    u, v = h[batch, i], h[batch, j]
    pair = cat([u+v, xp.abs(u-v), attrs[..., :2], xp.abs(attrs[..., 2:3])])
    return m, linear(xp.tanh(linear(pair, "pair")), "joint")[..., 0]


def choose(marginal, edges, interaction, keep, physical_id):
    """Greedily remove the cheapest current action. Stable spatial tie break."""
    n = len(marginal)
    if not 0 <= keep <= n or len(physical_id) != n or not np.isfinite(marginal).all():
        raise ValueError("Invalid capacity, identifiers or scores")
    if interaction is None or not len(interaction):
        return np.sort(np.lexsort((physical_id, -marginal))[:keep])
    if len(interaction) != len(edges) or not np.isfinite(interaction).all():
        raise ValueError("Invalid pair scores")
    # Rows represent corrections to the conditional deletion cost.
    coupling = np.zeros((n, n), dtype=marginal.dtype)
    i, j = edges.T
    coupling[i, j] = coupling[j, i] = interaction
    order = np.argsort(physical_id, kind="stable")
    cost = marginal.copy()
    for _ in range(n-keep):
        idx = order[np.argmin(cost[order])]
        cost -= coupling[idx]
        cost[idx] = np.inf
    # Retain original physical write order after choosing set membership.
    return np.flatnonzero(np.isfinite(cost))
