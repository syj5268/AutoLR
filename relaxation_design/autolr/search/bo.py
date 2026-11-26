from __future__ import annotations

import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, WhiteKernel

_FRAMEWORK_DIR = Path(__file__).resolve().parent.parent.parent
if str(_FRAMEWORK_DIR) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK_DIR))

from llm import common  # noqa: E402

from ..family_space import resolve_family_k_max  # noqa: E402
from .base import Proposal  # noqa: E402
from .evidence import Evidence  # noqa: E402

MAX_FAMILIES = 22
PRIOR_STD_FALLBACK = 1e3
_NORMALISED_LO, _NORMALISED_HI = -0.01, 1.01

Mask = tuple[int, ...]


class TanimotoKernel(Kernel):
    _EPS = 1e-8

    def __init__(self) -> None:
        pass

    def __call__(self, X, Y=None, eval_gradient=False):
        X = np.asarray(X, dtype=float)
        Y_arr = X if Y is None else np.asarray(Y, dtype=float)
        intersection = X @ Y_arr.T
        union = X.sum(axis=1, keepdims=True) + Y_arr.sum(axis=1, keepdims=True).T - intersection
        K = intersection / np.maximum(union, self._EPS)
        if not eval_gradient:
            return K
        if Y is not None:
            raise ValueError("gradient can only be evaluated when Y is None")
        return K, np.empty((X.shape[0], X.shape[0], 0))

    def diag(self, X):
        return np.ones(np.asarray(X).shape[0])

    def is_stationary(self):
        return False

    def __repr__(self) -> str:
        return "TanimotoKernel()"


class _TanimotoGP:
    def __init__(self, n_restarts: int, seed: int) -> None:
        self.n_restarts = n_restarts
        self.seed = seed
        self._model: GaussianProcessRegressor | None = None
        self.n_obs = 0

    @property
    def version(self) -> str:
        return f"tanimoto_gp-n{self.n_obs}"

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.n_obs = len(y)
        if self.n_obs == 0:
            self._model = None
            return
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * TanimotoKernel() + WhiteKernel(
            noise_level=1e-2, noise_level_bounds=(1e-8, 1e2)
        )
        model = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=self.n_restarts,
            random_state=self.seed,
        )
        model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        self._model = model

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=float)
        if self._model is None:
            return np.zeros(len(X)), np.full(len(X), PRIOR_STD_FALLBACK)
        mean, std = self._model.predict(X, return_std=True)
        return mean, np.maximum(std, 1e-12)


def _enumerate_masks(m: int, k_max: int) -> list[Mask]:
    masks: list[Mask] = []
    for k in range(1, k_max + 1):
        for chosen in combinations(range(m), k):
            chosen_set = set(chosen)
            masks.append(tuple(1 if i in chosen_set else 0 for i in range(m)))
    return masks


def failure_penalty(finite_scores: Sequence[float]) -> float:
    if not finite_scores:
        return 0.0
    lo, hi = min(finite_scores), max(finite_scores)
    if lo >= _NORMALISED_LO and hi <= _NORMALISED_HI:
        return 0.0
    return lo - max(hi - lo, 1.0)


class _FamilyContext:
    def __init__(self, instance: dict[str, Any]) -> None:
        graph = common.load_graph(instance)
        names = graph.get("con_names") or []
        if not names:
            raise ValueError(f"graphs.json for {instance.get('paper_id')} lists no constraints")
        by_family: dict[str, list[int]] = {}
        for i, name in enumerate(names):
            by_family.setdefault(common.family_of(name), []).append(i + 1)
        self.family_order: list[str] = sorted(by_family)
        self.members: dict[str, list[int]] = {f: sorted(by_family[f]) for f in self.family_order}
        self._index: dict[str, int] = {f: i for i, f in enumerate(self.family_order)}

    @property
    def m(self) -> int:
        return len(self.family_order)

    def families_to_mask(self, families: Sequence[str]) -> Mask | None:
        mask = [0] * self.m
        for fam in families:
            pos = self._index.get(fam)
            if pos is None:
                return None
            mask[pos] = 1
        return tuple(mask)

    def mask_to_families(self, mask: Mask) -> list[str]:
        return [f for f, bit in zip(self.family_order, mask) if bit]

    def mask_to_indices(self, mask: Mask) -> tuple[int, ...]:
        indices: list[int] = []
        for fam, bit in zip(self.family_order, mask):
            if bit:
                indices.extend(self.members[fam])
        return tuple(sorted(indices))

    def indices_to_mask(self, indices: Sequence[int]) -> Mask | None:
        index_set = set(indices)
        mask = []
        covered_total = 0
        for fam in self.family_order:
            members = self.members[fam]
            covered = sum(1 for i in members if i in index_set)
            if covered == 0:
                mask.append(0)
            elif covered == len(members):
                mask.append(1)
                covered_total += covered
            else:
                return None
        if covered_total != len(index_set):
            return None
        return tuple(mask)


def family_space(instance: dict[str, Any], k_max: Any = None) -> tuple[_FamilyContext, list[Mask]]:
    ctx = _FamilyContext(instance)
    if ctx.m > MAX_FAMILIES:
        raise ValueError(
            f"paper {instance.get('paper_id')} has {ctx.m} constraint families; the search "
            f"enumerates 2^m candidates and supports at most {MAX_FAMILIES}"
        )
    resolved = resolve_family_k_max(None if k_max is None else int(k_max), ctx.m)
    return ctx, _enumerate_masks(ctx.m, min(max(resolved, 1), ctx.m))


def _mask_rows(evidence: Evidence, ctx: _FamilyContext) -> tuple[list[tuple[Any, Mask]], int]:
    rows: list[tuple[Any, Mask]] = []
    dropped = 0
    for entry in evidence.entries:
        mask = ctx.families_to_mask(entry.families) if entry.families else None
        if mask is None and getattr(entry, "indices", None):
            mask = ctx.indices_to_mask(entry.indices)
        if mask is None or not any(mask):
            dropped += 1
            continue
        rows.append((entry, mask))
    return rows, dropped


def _observations(evidence: Evidence, ctx: _FamilyContext) -> tuple[list[Mask], list[float], int]:
    rows: list[tuple[Mask, float | None]] = []
    finite: list[float] = []
    pairs, dropped = _mask_rows(evidence, ctx)
    for entry, mask in pairs:
        score = entry.dual_auc_score
        if score is not None and math.isfinite(float(score)):
            finite.append(float(score))
            rows.append((mask, float(score)))
        else:
            rows.append((mask, None))
    penalty = failure_penalty(finite)
    return (
        [m for m, _ in rows],
        [penalty if y is None else y for _, y in rows],
        dropped,
    )


class BOProposer:
    name = "bo"

    def __init__(self, cfg: dict[str, Any]) -> None:
        bo_cfg = dict(((cfg.get("stage2") or {}).get("bo")) or {})
        self.surrogate = str(bo_cfg.get("surrogate", "tanimoto"))
        if self.surrogate != "tanimoto":
            raise ValueError(
                f"unknown stage2.bo.surrogate: {self.surrogate!r} (only 'tanimoto' is implemented)"
            )
        self.seed = int(bo_cfg.get("seed", 0))
        self.ucb_beta = float(bo_cfg.get("ucb_beta", 2.0))
        self.k_max = bo_cfg.get("k_max")
        self.n_restarts = int(bo_cfg.get("gp_n_restarts", 2))
        self._rounds_proposed = 0
        self._contexts: dict[str, _FamilyContext] = {}
        self._spaces: dict[str, list[Mask]] = {}

    def _context(self, instance: dict[str, Any]) -> tuple[_FamilyContext, list[Mask]]:
        paper_id = str(instance["paper_id"])
        if paper_id not in self._contexts:
            ctx, space = family_space(instance, self.k_max)
            self._contexts[paper_id] = ctx
            self._spaces[paper_id] = space
        return self._contexts[paper_id], self._spaces[paper_id]

    def _proposal(
        self, ctx: _FamilyContext, mask: Mask, *, reasoning: str, analysis: str | None, extra: dict[str, Any]
    ) -> Proposal:
        return Proposal(
            indices=ctx.mask_to_indices(mask),
            families=ctx.mask_to_families(mask),
            reasoning=reasoning,
            analysis=analysis,
            source=self.name,
            extra=extra,
        )

    def _fit_surrogate(self, observed_masks: list[Mask], ys: list[float]) -> _TanimotoGP:
        gp = _TanimotoGP(self.n_restarts, self.seed)
        gp.fit(np.asarray(observed_masks, dtype=float), np.asarray(ys, dtype=float))
        return gp

    def propose(
        self, instance: dict[str, Any], evidence: Evidence, remaining: int = 1
    ) -> Proposal | None:
        ctx, space = self._context(instance)
        observed_masks, ys, dropped = _observations(evidence, ctx)
        seen = {tuple(m) for m in observed_masks}
        unevaluated = [m for m in space if m not in seen]
        if not unevaluated:
            return None

        usable = len(observed_masks)
        self._rounds_proposed += 1
        header = (
            f"[BO setup] {ctx.m} families, {len(space)} candidates; "
            f"{usable}/{usable + dropped} evidence entries usable"
            + (f" ({dropped} cut across families)" if dropped else "")
            if self._rounds_proposed == 1
            else None
        )
        return self._propose_ucb(ctx, evidence, unevaluated, observed_masks, ys, header)

    def _propose_ucb(
        self,
        ctx: _FamilyContext,
        evidence: Evidence,
        unevaluated: list[Mask],
        observed_masks: list[Mask],
        ys: list[float],
        header: str | None = None,
    ) -> Proposal | None:
        model = self._fit_surrogate(observed_masks, ys)
        model_version = model.version
        sqrt_beta = math.sqrt(self.ucb_beta)

        cand_mean, cand_std = model.predict(unevaluated)
        cand_ucb = cand_mean + sqrt_beta * cand_std
        order = sorted(range(len(unevaluated)), key=lambda i: (-cand_ucb[i], unevaluated[i]))

        notes: list[str] = []
        obs_mean, obs_std = model.predict(observed_masks)
        obs_ucb = obs_mean + sqrt_beta * obs_std
        if len(obs_ucb) and float(obs_ucb.max()) > float(cand_ucb.max()):
            argmax = observed_masks[int(obs_ucb.argmax())]
            notes.append(
                f"global UCB argmax is the already-evaluated {''.join(map(str, argmax))} "
                f"(ucb={float(obs_ucb.max()):.4g}); proposing the best unevaluated mask instead"
            )

        for i in order:
            mask = unevaluated[i]
            indices = ctx.mask_to_indices(mask)
            if evidence.is_duplicate(indices):
                notes.append(
                    f"skipped {''.join(map(str, mask))}: same constraint indices already evaluated"
                )
                continue
            score_line = (
                f"[UCB] {float(cand_ucb[i]):.4g} = mean {float(cand_mean[i]):.4g} "
                f"+ sqrt(beta {self.ucb_beta:g}) * uncertainty {float(cand_std[i]):.4g}"
            )
            extra: dict[str, Any] = {
                "phase": "ucb",
                "predicted_mean": float(cand_mean[i]),
                "predicted_std": float(cand_std[i]),
                "predicted_ucb": float(cand_ucb[i]),
                "model_version": model_version,
            }
            analysis = "\n".join(
                part for part in (header, score_line, "; ".join(notes) or None) if part
            )
            return self._proposal(
                ctx,
                mask,
                reasoning=(
                    f"highest-UCB unevaluated candidate "
                    f"(mean={float(cand_mean[i]):.4g}, std={float(cand_std[i]):.4g})"
                ),
                analysis=analysis or None,
                extra=extra,
            )
        return None
