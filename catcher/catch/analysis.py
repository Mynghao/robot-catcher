"""Numbers for the catch test's report.

Two parts. From the prediction table alone (no arm): how wrong the mean path is at each lead time,
whether the predicted standard deviation tells the easy throws from the hard ones at a given lead
time, and whether sampled futures lie nearer the truth than the mean does. From the episodes: catch
rates with their uncertainty, and each way of planning against another on the same throws.
"""

from __future__ import annotations

import math

import numpy as np

from .arm import CATCH_RADIUS
from .episode import Throw
from .planner import PlanConfig
from .rollouts import tube_samples

LEADS = (("0_to_0p25s", 0.0, 0.25), ("0p25_to_0p5s", 0.25, 0.5), ("0p5_to_1s", 0.5, 1.0), ("1_to_2s", 1.0, 2.0))
CHI2_3D_90 = 6.251388631170325


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation; nan for fewer than three points or a constant input."""
    if len(a) < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    spread = math.sqrt(float(ra @ ra) * float(rb @ rb))
    return float(ra @ rb / spread) if spread > 0 else float("nan")


def energy_score(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """A proper score for a set of sampled positions (S, ..., 3) against the truth (..., 3): the mean
    distance to the truth less half the mean distance between samples. Lower is better, and one
    sample alone scores its plain distance. A set too tight around a wrong place, or too wide
    around a right one, both score worse than the honest spread."""
    S = len(samples)
    to_truth = np.linalg.norm(samples - truth, axis=-1).mean(0)
    if S == 1:
        return to_truth
    # Between different samples only: with a few of them, counting each against itself would favour narrow sets.
    between = sum(np.linalg.norm(samples[i] - samples[i + 1:], axis=-1).sum(0) for i in range(S - 1)) / (S * (S - 1) / 2)
    return to_truth - 0.5 * between


class PredictionStats:
    """Gathers, over throws, how the table's predictions compare with what the ball did."""

    def __init__(self, tube_futures: int = 32, seed: int = 0, every: int = 5):
        self.z = np.random.default_rng(seed).normal(size=(tube_futures, 3))
        self.every = every  # of the predicted points, every this many is scored: 0.1 s apart
        self.rows: dict[str, list] = {}
        self.updates = 0

    def add(self, throw: Throw, cfg: PlanConfig = PlanConfig()) -> None:
        P, stride, dt = throw.points, throw.stride, throw.dt
        ahead = stride * np.arange(1, P + 1)  # steps after an update's last observation
        chance, _ = throw.first_chance(cfg)
        bounces = throw.bounce_times[np.isfinite(throw.bounce_times)]
        for update, step in enumerate(throw.window_step):
            index = step + ahead
            # Scored: every few points, and the moment the ball could first be caught, while the clip lasts.
            valid = (index < min(throw.length, len(throw.truth))) & ((np.arange(1, P + 1) % self.every == 0) | (index == chance))
            if not valid.any():
                continue
            index = index[valid]
            truth = throw.truth[index]
            mean, std = throw.mean[update][valid].astype(float), throw.std[update][valid].astype(float)
            sets = {name: value[update].astype(float)[:, valid] for name, value in throw.samples.items()}
            sets["tube"] = tube_samples(mean, std, self.z)
            columns = {
                "lead": ahead[valid] * dt, "error": np.linalg.norm(mean - truth, axis=-1), "sigma": np.sqrt((std**2).sum(-1)),
                "inside90": (((mean - truth) / np.maximum(std, 1e-9))**2).sum(-1) <= CHI2_3D_90,
                "bounced": ((bounces[None, :] > step * dt) & (bounces[None, :] <= index[:, None] * dt)).sum(1),
                "at_chance": index == chance,
            }
            for name, samples in sets.items():
                distance = np.linalg.norm(samples - truth, axis=-1)  # (S, n)
                columns[f"{name}_best"] = distance.min(0)
                columns[f"{name}_best8"] = distance[:8].min(0)
                columns[f"{name}_energy"] = energy_score(samples, truth)
                columns[f"{name}_spread"] = np.sqrt(((samples - samples.mean(0))**2).sum(-1).mean(0))
                columns[f"{name}_centre_error"] = np.linalg.norm(samples.mean(0) - truth, axis=-1)
                columns[f"{name}_near"] = (distance < CATCH_RADIUS).mean(0)
            for key, value in columns.items():
                self.rows.setdefault(key, []).append(np.asarray(value, dtype=np.float32))
            self.updates += 1

    def summary(self) -> dict:
        data = {key: np.concatenate(value) for key, value in self.rows.items()}
        for key in ("inside90", "at_chance"):
            data[key] = data[key] > 0.5
        names = sorted(key[:-len("_best")] for key in data if key.endswith("_best"))
        out = {"points": int(len(data["lead"])), "updates": self.updates, "samplers": names}

        def describe(where: np.ndarray) -> dict:
            if not where.any():
                return {"points": 0}
            error, sigma = data["error"][where], data["sigma"][where]
            # At one lead time, across throws: does a larger predicted spread go with a larger error?
            leads = np.round(data["lead"][where] * 100).astype(int)
            rho, weight, ratio = [], [], []
            for lead in np.unique(leads):
                at = leads == lead
                if at.sum() >= 50:
                    rho.append(spearman(sigma[at], error[at]))
                    weight.append(at.sum())
                    low, high = np.quantile(sigma[at], [0.2, 0.8])
                    ratio.append(np.median(error[at][sigma[at] >= high]) / max(np.median(error[at][sigma[at] <= low]), 1e-9))
            row = {
                "points": int(where.sum()),
                "mean_error_rmse": float(np.sqrt((error**2).mean())), "mean_error_median": float(np.median(error)),
                "mean_within_cup": float((error < CATCH_RADIUS).mean()), "sigma_median": float(np.median(sigma)),
                "coverage_90": float(data["inside90"][where].mean()),
                "sigma_error_rank_correlation": float(np.average(rho, weights=weight)) if rho else float("nan"),
                "error_ratio_top_to_bottom_sigma_fifth": float(np.average(ratio, weights=weight)) if ratio else float("nan"),
            }
            for name in names:
                best = data[f"{name}_best"][where]
                row[name] = {
                    "energy_score": float(data[f"{name}_energy"][where].mean()),
                    "best_of_all_median": float(np.median(best)), "best_of_8_median": float(np.median(data[f"{name}_best8"][where])),
                    "any_within_cup": float((best < CATCH_RADIUS).mean()), "share_within_cup": float(data[f"{name}_near"][where].mean()),
                    "spread_rms": float(np.sqrt((data[f"{name}_spread"][where]**2).mean())),
                    "centre_error_rmse": float(np.sqrt((data[f"{name}_centre_error"][where]**2).mean())),
                }
                row[name]["spread_to_error"] = row[name]["spread_rms"] / max(row[name]["centre_error_rmse"], 1e-9)
            row["mean_energy_score"] = float(error.mean())  # a single path scores its distance
            return row

        for label, low, high in LEADS:
            band = (data["lead"] > low + 1e-9) & (data["lead"] <= high + 1e-9)
            out[f"lead_{label}"] = describe(band)
            out[f"lead_{label}_no_bounce_between"] = describe(band & (data["bounced"] == 0))
            out[f"lead_{label}_bounce_between"] = describe(band & (data["bounced"] > 0))
            out[f"catch_point_lead_{label}"] = describe(band & data["at_chance"])
        return out


def wilson(caught: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% interval for a rate from `caught` of n."""
    if n == 0:
        return float("nan"), float("nan")
    p = caught / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def mcnemar(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided p-value that a and b (booleans on the same throws) succeed equally often."""
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def paired_difference(a: np.ndarray, b: np.ndarray, groups: np.ndarray, resamples: int = 4000, seed: int = 0) -> dict:
    """rate(a) - rate(b) on the same throws, with a 95% interval from resampling whole groups
    (rooms): throws in one room are not independent of each other."""
    a, b = a.astype(float), b.astype(float)
    _, group = np.unique(groups, return_inverse=True)
    count = np.bincount(group).astype(float)
    sum_a, sum_b = np.bincount(group, a), np.bincount(group, b)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(count), size=(resamples, len(count)))
    n = count[draws].sum(1)
    difference = (sum_a[draws].sum(1) - sum_b[draws].sum(1)) / n
    low, high = np.quantile(difference, [0.025, 0.975])
    return {"difference": float(a.mean() - b.mean()), "low": float(low), "high": float(high),
            "p_value": mcnemar(a > 0, b > 0), "only_first": int(((a > 0) & (b == 0)).sum()), "only_second": int(((b > 0) & (a == 0)).sum())}


def rate(success: np.ndarray) -> dict:
    low, high = wilson(int(success.sum()), len(success))
    return {"n": int(len(success)), "caught": int(success.sum()), "rate": float(success.mean()) if len(success) else float("nan"),
            "low": low, "high": high}
