import math
import numpy as np
from config import COST, BENEFIT, CAP_RATE, TEST_N

GAIN_TP = BENEFIT - COST      # +60 : contacted and subscribed
LOSS_FP = -COST               # -20 : contacted, did not subscribe
THRESHOLD = COST / BENEFIT    # 0.25: contact iff 80p - 20 > 0


def cap_k(n: int, cap_rate: float = CAP_RATE) -> int:
    return math.floor(n * cap_rate + 1e-9)


def select_targets(p, cap_rate: float = CAP_RATE, threshold: float = THRESHOLD):
    """Top-K by probability (K = floor(cap_rate*n)), keeping only p > threshold."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(-p, kind="stable")
    n_cand = int((p > threshold).sum())
    take = min(cap_k(n, cap_rate), n_cand)
    mask = np.zeros(n, dtype=bool)
    mask[order[:take]] = True
    return mask


def total_profit(y, mask) -> float:
    y = np.asarray(y).astype(bool)
    mask = np.asarray(mask).astype(bool)
    tp = int((mask & y).sum())
    fp = int((mask & ~y).sum())
    return GAIN_TP * tp + LOSS_FP * fp


def scaled_profit(y, p, n_target: int = TEST_N, **kw) -> float:
    """Profit of the selection rule on this fold, scaled to n_target clients."""
    mask = select_targets(p, **kw)
    return total_profit(y, mask) / len(y) * n_target
