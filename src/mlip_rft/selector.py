"""Deterministic relaxed-winner selection for active-learning campaigns."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ase.io
from ase import Atoms


@dataclass(frozen=True)
class _Candidate:
    """A relaxed winner with its stable input order and selection score."""

    index: int
    atoms: Atoms
    energy_per_atom: float


class AdaptiveEnergyBinSelector:
    """Select low-energy representatives from adaptive energy bins."""

    def __init__(
        self,
        n_configs: int = 6,
        *,
        initial_bin_width: float = 0.5,
        shrink_factor: float = 0.8,
        minimum_bin_width: float = 1.0e-6,
        role_key: str = "cmaes_role",
        relaxed_role: str = "relaxed_winner",
        energy_info_keys: Sequence[str] = ("mlip_energy", "energy"),
        group_key: str | None = None,
    ) -> None:
        if n_configs <= 0:
            raise ValueError("n_configs must be positive")
        if initial_bin_width <= 0:
            raise ValueError("initial_bin_width must be positive")
        if not 0 < shrink_factor < 1:
            raise ValueError("shrink_factor must lie strictly between 0 and 1")
        if minimum_bin_width <= 0:
            raise ValueError("minimum_bin_width must be positive")

        self.n_configs = n_configs
        self.initial_bin_width = initial_bin_width
        self.shrink_factor = shrink_factor
        self.minimum_bin_width = minimum_bin_width
        self.role_key = role_key
        self.relaxed_role = relaxed_role
        self.energy_info_keys = tuple(energy_info_keys)
        self.group_key = group_key
        self.last_effective_bin_width: float | dict[str, float] | None = None
        self.last_number_of_bins: int | dict[str, int] | None = None
        self.last_used_degenerate_fill: bool | dict[str, bool] = False

    @staticmethod
    def _flatten(
        configs: Sequence[Atoms] | Sequence[Sequence[Atoms]],
    ) -> list[Atoms]:
        if not configs:
            return []
        first = configs[0]
        if isinstance(first, Atoms):
            return list(configs)  # type: ignore[arg-type]
        return [atoms for group in configs for atoms in group]  # type: ignore[misc]

    def _energy(self, atoms: Atoms) -> float:
        try:
            return float(atoms.get_potential_energy())
        except Exception:
            for key in self.energy_info_keys:
                if key in atoms.info:
                    return float(atoms.info[key])
        raise ValueError(
            "Relaxed winner has no calculator energy and none of "
            f"{self.energy_info_keys!r} in atoms.info"
        )

    @staticmethod
    def _build_bins(
        candidates: list[_Candidate], width: float
    ) -> list[list[_Candidate]]:
        bins: list[list[_Candidate]] = []
        index = 0
        while index < len(candidates):
            start = candidates[index].energy_per_atom
            upper = start + width
            current: list[_Candidate] = []
            while (
                index < len(candidates)
                and candidates[index].energy_per_atom < upper
            ):
                current.append(candidates[index])
                index += 1
            bins.append(current)
        return bins

    def _select_group(
        self, relaxed: list[Atoms]
    ) -> tuple[list[Atoms], float, int, bool]:
        """Bin-and-pick within one homogeneous group of relaxed winners."""
        if len(relaxed) < self.n_configs:
            raise ValueError(
                f"Need at least {self.n_configs} relaxed winners; "
                f"got {len(relaxed)}"
            )

        candidates = sorted(
            (
                _Candidate(index, atoms, self._energy(atoms) / len(atoms))
                for index, atoms in enumerate(relaxed)
            ),
            key=lambda candidate: (candidate.energy_per_atom, candidate.index),
        )

        width = self.initial_bin_width
        bins = self._build_bins(candidates, width)
        while len(bins) < self.n_configs and width > self.minimum_bin_width:
            next_width = max(
                width * self.shrink_factor, self.minimum_bin_width
            )
            if next_width == width:
                break
            width = next_width
            bins = self._build_bins(candidates, width)

        selected = [bucket[0] for bucket in bins[: self.n_configs]]
        used_indices = {candidate.index for candidate in selected}
        used_degenerate_fill = len(selected) < self.n_configs
        if used_degenerate_fill:
            for candidate in candidates:
                if candidate.index in used_indices:
                    continue
                selected.append(candidate)
                used_indices.add(candidate.index)
                if len(selected) == self.n_configs:
                    break

        return (
            [candidate.atoms for candidate in selected],
            width,
            len(bins),
            used_degenerate_fill,
        )

    def select(
        self,
        configs: Sequence[Atoms] | Sequence[Sequence[Atoms]],
        reference: list[Atoms] | None = None,
    ) -> list[Atoms]:
        """Select relaxed winners, ignoring the optional generic reference.

        When ``group_key`` is set, relaxed winners are first partitioned by
        ``atoms.info[group_key]`` (e.g. founder stoichiometry) and each group
        is independently binned and selected, then the results are combined.
        This keeps energy comparisons within a group meaningful when the
        campaign samples multiple stoichiometries at once.
        """
        del reference
        flat = self._flatten(configs)
        relaxed = [
            atoms
            for atoms in flat
            if atoms.info.get(self.role_key) == self.relaxed_role
        ]

        if self.group_key is None:
            selected, width, n_bins, degenerate = self._select_group(relaxed)
            self.last_effective_bin_width = width
            self.last_number_of_bins = n_bins
            self.last_used_degenerate_fill = degenerate
            return selected

        groups: dict[str, list[Atoms]] = {}
        for atoms in relaxed:
            key = str(atoms.info.get(self.group_key))
            groups.setdefault(key, []).append(atoms)
        if not groups:
            raise ValueError(
                f"Need at least {self.n_configs} relaxed winners; got 0"
            )

        selected_all: list[Atoms] = []
        widths: dict[str, float] = {}
        bin_counts: dict[str, int] = {}
        degenerate_fills: dict[str, bool] = {}
        for key in sorted(groups):
            try:
                selected, width, n_bins, degenerate = self._select_group(
                    groups[key]
                )
            except ValueError as exc:
                raise ValueError(f"Group {key!r}: {exc}") from exc
            selected_all.extend(selected)
            widths[key] = width
            bin_counts[key] = n_bins
            degenerate_fills[key] = degenerate

        self.last_effective_bin_width = widths
        self.last_number_of_bins = bin_counts
        self.last_used_degenerate_fill = degenerate_fills
        return selected_all


def _as_paths(value: Path | list[Path]) -> list[Path]:
    if isinstance(value, (str, Path)):
        return [Path(value)]
    return [Path(path) for path in value]


class EnergyBinSelectorActor:
    """TOML-configurable remote-handler actor around the selector."""

    eligible_roles: tuple[str, ...] = ("relaxed_winner",)

    def __init__(self, **settings: Any) -> None:
        self.n_configs_by_iteration = settings.pop(
            "n_configs_by_iteration", None
        )
        if self.n_configs_by_iteration is not None and (
            not isinstance(self.n_configs_by_iteration, list)
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
                for value in self.n_configs_by_iteration
            )
        ):
            raise ValueError(
                "n_configs_by_iteration must be positive integers."
            )
        self.settings = settings
        self.selector = AdaptiveEnergyBinSelector(**settings)
        self._iteration = 0
        self._output: Path | None = None
        self._selected: list[Atoms] = []

    def update(
        self,
        calcdir: Path,
        actor_input: Path | list[Path],
        **kwargs: object,
    ) -> None:
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected selector kwargs: {unknown}")
        if self.n_configs_by_iteration is not None:
            try:
                n_configs = self.n_configs_by_iteration[self._iteration]
            except IndexError as exc:
                raise RuntimeError(
                    "Selector received too many iterations."
                ) from exc
            self.selector = AdaptiveEnergyBinSelector(
                **(self.settings | {"n_configs": n_configs})
            )
        self._iteration += 1
        configs: list[Atoms] = []
        for path in _as_paths(actor_input):
            configs.extend(ase.io.read(path, index=":"))
        self._selected = self.selector.select(configs)
        output_dir = Path(calcdir) / "selection"
        output_dir.mkdir(parents=True, exist_ok=True)
        self._output = output_dir / "selected_relaxed_winners.extxyz"
        ase.io.write(self._output, self._selected, format="extxyz")

    def get_selected_configs(self) -> Path:
        if self._output is None:
            raise RuntimeError(
                "update() must be called before get_selected_configs()"
            )
        return self._output

    get_output = get_selected_configs

    def get_archive_metadata(self) -> dict[str, object]:
        return {
            "selector": type(self.selector).__name__,
            "n_selected": len(self._selected),
            "requested_bin_width_eV_per_atom": self.selector.initial_bin_width,
            "effective_bin_width_eV_per_atom": self.selector.last_effective_bin_width,
            "number_of_bins": self.selector.last_number_of_bins,
            "used_degenerate_fill": self.selector.last_used_degenerate_fill,
            "selected_cmaes_run_ids": [
                atoms.info.get("cmaes_run_id") for atoms in self._selected
            ],
        }


__all__ = ["AdaptiveEnergyBinSelector", "EnergyBinSelectorActor"]
