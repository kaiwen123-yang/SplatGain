"""Reproduce historical pooled PSNR on hosts with different libm log10 implementations."""
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from functools import lru_cache


@lru_cache(maxsize=4096, typed=True)
def pooled_psnr(channels, sse):
    """Keep the binary64 quotient and final scaling. Fix only the logarithm.

    Both inputs are positive counts for the existing non-perfect reconstructions.
    Zero error is outside this finite table format. Never clamp it to an epsilon.
    """
    if type(channels) is not int or type(sse) is not int:
        raise TypeError("expected integer channel and error counts")
    if channels <= 0 or sse <= 0:
        raise ValueError("finite PSNR requires positive channel and error counts")
    ratio = 255**2 * channels / sse
    with localcontext(Context(prec=60, rounding=ROUND_HALF_EVEN)):
        logarithm = Decimal.from_float(ratio).log10()
    return 10 * float(logarithm)
