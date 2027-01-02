"""Load complete, traceable material profiles without importing CAD libraries."""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from math import fsum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._config import unique_fields
from ..surfaces import SURFACE_TAGS
from .models import (
    Air,
    AirLayer,
    DoublePanel,
    FacingBacking,
    JCALModel,
    JCAModel,
    KelvinVoigtPlate,
    LimpMembrane,
    LimpSheet,
    MassLawPanel,
    MikiModel,
    PassiveImpedance,
    PermeableFacing,
    PorousLayer,
    PorousStack,
    ResistiveFacing,
    ResistiveMaterial,
    ResistiveSheet,
    RigidAirGap,
    StackLayer,
    ThinPlate,
    _frequency_band,
    _incidence_cosine,
    _local_absorption,
    _positive,
)

Facing = LimpMembrane | PermeableFacing | ResistiveFacing
_Panel = MassLawPanel | DoublePanel
Boundary = FacingBacking | Facing | ResistiveMaterial | _Panel
_ExtendedModel = _Panel | tuple[PorousStack, Facing | None]
_EXTENDED_ERROR = (
    "extended reaction requires a porous layer or stack with a rigid or mass-law termination, "
    "a mass-law panel, double panel or thin plate"
)
_INTERNAL = {"air_layer": AirLayer, "limp_sheet": LimpSheet, "resistive_sheet": ResistiveSheet}
_MODELS = {
    "miki": MikiModel,
    "jca": JCAModel,
    "jcal": JCALModel,
    "porous_stack": PorousStack,
    "resistive": ResistiveMaterial,
    "mass_law_panel": MassLawPanel,
    "double_panel": DoublePanel,
    "thin_plate": ThinPlate,
    "kelvin_voigt_plate": KelvinVoigtPlate,
    "passive_impedance": PassiveImpedance,
    "limp_membrane": LimpMembrane,
    "permeable_facing": PermeableFacing,
    "resistive_facing": ResistiveFacing,
}


def _model_kind(model: Boundary) -> str:
    """Require the whole assembly to replay exactly from registered JSON types."""
    # A subclass can change the impedance while keeping all its parent's fields.
    kind = next((name for name, cls in _MODELS.items() if type(model) is cls), None)
    if kind is None:
        raise ValueError(f"unsupported boundary model {type(model).__name__}")
    if isinstance(model, Facing) and type(model.backing) is not RigidAirGap:
        _model_kind(model.backing)
    elif isinstance(model, PorousStack):
        for layer in model.layers:
            if type(layer) not in _INTERNAL.values():
                _model_kind(layer)
    return kind


def _text(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")


def _frequency_grid(frequencies_hz: ArrayLike) -> NDArray[np.float64]:
    """Keep booleans in mixed lists from being promoted to 1 Hz."""
    if np.ma.isMaskedArray(frequencies_hz):
        raise ValueError("frequencies_hz must not be masked")
    if isinstance(frequencies_hz, np.ndarray) and frequencies_hz.dtype.kind in "iuf":
        grid = np.asarray(frequencies_hz, dtype=np.float64)
    else:
        values = np.asarray(frequencies_hz, dtype=object)
        if values.ndim != 1:
            raise ValueError("frequencies_hz must be a vector")
        grid = np.array([_positive("frequencies_hz", value) for value in values])
    if grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid) & (grid > 0)):
        raise ValueError("frequencies_hz must be a nonempty vector of finite positive numbers")
    return grid


def _absorption_band_grid(center_hz: float, width: str) -> NDArray[np.float64]:
    center = _positive("center_hz", center_hz)
    if not isinstance(width, str) or width not in ("octave", "third-octave"):
        raise ValueError("width must be octave or third-octave")
    half, count = (0.5, 257) if width == "octave" else (1 / 6, 129)
    with np.errstate(over="ignore"):
        return center * np.exp2(np.linspace(-half, half, count))


def _hz(value: float) -> str:
    """Preserve differences smaller than one hertz at a band edge."""
    return str(float(value)).removesuffix(".0")


@dataclass(frozen=True, kw_only=True)
class MaterialSource:
    """Origin of the parameters or scattering coefficient, independent of the equations."""

    kind: Literal["illustrative", "literature", "measurement"]
    reference: str
    conditions: str
    frequency_range_hz: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("illustrative", "literature", "measurement"):
            raise ValueError("kind must be illustrative, literature or measurement")
        _text(self.reference, "reference")
        _text(self.conditions, "conditions")
        if self.frequency_range_hz is not None:
            object.__setattr__(self, "frequency_range_hz", _frequency_band(self.frequency_range_hz))


@dataclass(frozen=True, kw_only=True)
class MaterialSpec:
    """One normal-incidence boundary and its high-frequency scattering fraction."""

    model: Boundary
    scattering: float
    model_source: str
    scattering_source: str
    backing_source: str | None = None

    def __post_init__(self) -> None:
        _model_kind(self.model)
        if type(self.scattering) not in (int, float) or not 0.1 <= self.scattering <= 1:
            raise ValueError("scattering must be a number in [0.1, 1]")
        _text(self.model_source, "model_source")
        _text(self.scattering_source, "scattering_source")
        if self.backing_source is not None:
            _text(self.backing_source, "backing_source")
            if not isinstance(self.model, Facing):
                raise ValueError(
                    "backing_source requires a limp_membrane, permeable_facing or resistive_facing"
                )

    def source_ids(self, *, include_scattering: bool = True) -> tuple[str, ...]:
        """The model source covers the entire assembly unless a backing source is given."""
        ids = [self.model_source]
        if include_scattering:
            ids.append(self.scattering_source)
        if self.backing_source is not None:
            ids.append(self.backing_source)
        return tuple(ids)

    def _extended_model(self) -> _ExtendedModel | None:
        if isinstance(self.model, _Panel):
            return self.model
        facing = self.model if isinstance(self.model, Facing) else None
        body = facing.backing if facing is not None else self.model
        if isinstance(body, PorousLayer):
            body = PorousStack((body,))
        if isinstance(body, PorousStack) and not isinstance(body.termination, PassiveImpedance):
            return body, facing
        return None

    @property
    def supports_extended_reaction(self) -> bool:
        """The body or its exterior load has a known oblique plane-wave response."""
        return self._extended_model() is not None

    def _reaction_model(self, extended_reaction: bool) -> _ExtendedModel | None:
        if type(extended_reaction) is not bool:
            raise ValueError("extended_reaction must be a boolean")
        if not extended_reaction:
            return None
        model = self._extended_model()
        if model is None:
            raise ValueError(_EXTENDED_ERROR)
        return model

    def diffuse_absorption(
        self, f_hz: ArrayLike, *, air: Air = Air(), extended_reaction: bool = False
    ) -> NDArray[np.float64]:
        """Diffuse energy lost from the cabin before any scattering split."""
        model = self._reaction_model(extended_reaction)
        if model is None:
            return self.model.diffuse_absorption(f_hz, air=air)
        if isinstance(model, _Panel):
            return model._extended_diffuse(f_hz, air)
        body, facing = model
        return body._extended_diffuse(f_hz, air, facing)

    def specular_gain(
        self,
        f_hz: ArrayLike,
        *,
        incidence_cosine: float,
        air: Air = Air(),
        extended_reaction: bool = False,
    ) -> NDArray[np.complex128]:
        """Complex pressure gain after scattering, with optional extended reaction."""
        model = self._reaction_model(extended_reaction)
        if isinstance(model, _Panel):
            reflection = model.plane_wave_reflection(
                f_hz, incidence_cosine=incidence_cosine, air=air
            )
        elif model is not None:
            body, facing = model
            reflection = body._reflection(f_hz, incidence_cosine, air, facing)
        else:
            cosine = _incidence_cosine(incidence_cosine)
            if not isinstance(air, Air):
                raise ValueError("air must be an Air instance")
            z0 = _positive("air.z0", air.z0)
            p, v = self.model._local_state(f_hz, air)
            reflection = (p * cosine - z0 * v) / (p * cosine + z0 * v)
        # Pressure scales with the square root of the retained specular energy fraction.
        return np.sqrt(1 - self.scattering) * reflection


@dataclass(frozen=True, kw_only=True)
class _MaterialRecords:
    """Self-contained surface records, including all their source references."""

    sources: Mapping[str, MaterialSource]
    surfaces: Mapping[str, MaterialSpec]

    def __post_init__(self) -> None:
        if not isinstance(self.sources, Mapping) or not isinstance(self.surfaces, Mapping):
            raise ValueError("sources and surfaces must be mappings")
        for key, source in self.sources.items():
            _text(key, "source ID")
            if not isinstance(source, MaterialSource):
                raise ValueError(f"invalid source {key}")
        for tag in self.surfaces:
            _text(tag, "surface tag")
        if extra := self.surfaces.keys() - SURFACE_TAGS:
            raise ValueError(f"unknown surface tags: {', '.join(sorted(extra))}")
        for tag, spec in self.surfaces.items():
            if not isinstance(spec, MaterialSpec):
                raise ValueError(f"{tag} requires a MaterialSpec")
            if tag == "seat_leather" and not isinstance(
                spec.model, (LimpMembrane, PermeableFacing)
            ):
                # A fit for the whole seat must not be a constant resistor in branch form.
                if not isinstance(spec.model, PassiveImpedance) or not any(
                    mass or stiffness for mass, _, stiffness in spec.model.branches
                ):
                    raise ValueError(
                        "seat_leather requires a limp_membrane or permeable_facing over a backing "
                        "or a passive_impedance with mass or stiffness for the whole assembly"
                    )
            for key in spec.source_ids():
                if key not in self.sources:
                    raise ValueError(f"{tag} references unknown source {key!r}")
        # Snapshot input dictionaries so a caller cannot invalidate an existing profile.
        object.__setattr__(self, "sources", MappingProxyType(dict(self.sources)))
        object.__setattr__(self, "surfaces", MappingProxyType(dict(self.surfaces)))

    def exposed_tags(self, tags: Iterable[str]) -> list[str]:
        """Check the surface names and return one entry per exposed material."""
        if isinstance(tags, str) or not isinstance(tags, Iterable):
            raise ValueError("expected a sequence of surface tags")
        used = set()
        for tag in tags:
            if not isinstance(tag, str) or tag not in self.surfaces:
                raise ValueError(f"unknown surface tag {tag!r}")
            used.add(tag)
        if not used:
            raise ValueError("expected one or more known surface tags")
        return sorted(used)

    def check_source_bands(
        self, tag: str, frequencies_hz: ArrayLike, *, include_scattering: bool = True
    ) -> None:
        """Check an evaluation grid against the inclusive ranges declared for one surface."""
        if not isinstance(tag, str) or tag not in self.surfaces:
            raise ValueError(f"unknown surface tag {tag!r}")
        if type(include_scattering) is not bool:
            raise ValueError("include_scattering must be a boolean")
        grid = _frequency_grid(frequencies_hz)
        ids = self.surfaces[tag].source_ids(include_scattering=include_scattering)
        for key in dict.fromkeys(ids):
            bounds = self.sources[key].frequency_range_hz
            if bounds is None:
                continue
            low, high = bounds
            outside = grid[(grid < low) | (grid > high)]
            if outside.size:
                raise ValueError(
                    f"{tag} source {key!r}: {_hz(outside[0])} Hz outside "
                    f"[{_hz(low)}, {_hz(high)}] Hz"
                )

    def absorption_range(
        self,
        tag: str,
        frequencies_hz: ArrayLike,
        *,
        max_angle_deg: float = 90,
        air: Air = Air(),
    ) -> NDArray[np.float64]:
        """Minimum and maximum α per frequency from normal to max_angle_deg.

        Each row covers all angles in the interval under local reaction, before
        scattering. At 90 degrees use the grazing limit.
        """
        angle = _positive("max_angle_deg", max_angle_deg, allow_zero=True)
        if angle > 90:
            raise ValueError("max_angle_deg must be at most 90")
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        grid = _frequency_grid(frequencies_hz)
        self.check_source_bands(tag, grid, include_scattering=False)
        edge = np.sin(np.deg2rad(90 - angle))  # Exact zero at grazing incidence.
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                p, v = self.surfaces[tag].model._local_state(grid, air)
                p = p / _positive("air.z0", air.z0)
                # With u = cos(theta), the derivative has the sign of v² - |u p|².
                # At a velocity node all angles give zero. Evaluate at u = 1 there.
                size = np.abs(p)
                peak = np.divide(v, size, out=np.ones_like(size), where=(size > v) & (v > 0))
                high = _local_absorption(p * np.maximum(edge, peak), v)
                low = np.zeros_like(high)
                if edge > 0:
                    low = np.minimum(_local_absorption(p, v), _local_absorption(p * edge, v))
        except ArithmeticError as exc:
            raise ValueError(f"{tag}: absorption range calculation failed ({exc})") from exc
        return np.column_stack((low, high))

    def sample_absorption_band(
        self,
        tag: str,
        center_hz: float,
        *,
        width: str,
        incidence: str,
        air: Air = Air(),
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return frequencies and absorption before scattering, including both band edges.

        Choose octave or third-octave and normal, diffuse or extended-diffuse.
        The samples describe variation within an ideal base-two band. No
        measurement filter or spectral weighting is assumed.
        """
        grid = _absorption_band_grid(center_hz, width)
        if not isinstance(incidence, str) or incidence not in (
            "normal",
            "diffuse",
            "extended-diffuse",
        ):
            raise ValueError("incidence must be normal, diffuse or extended-diffuse")
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        self.check_source_bands(tag, grid, include_scattering=False)
        surface = self.surfaces[tag]
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                if incidence == "normal":
                    alpha = surface.model.absorption(grid, air=air)
                else:
                    alpha = surface.diffuse_absorption(
                        grid, air=air, extended_reaction=incidence == "extended-diffuse"
                    )
            if not np.all((0 <= alpha) & (alpha <= 1)):
                raise ValueError("absorption must be finite and in [0, 1]")
        except (ArithmeticError, ValueError) as exc:
            raise ValueError(f"{tag} {width} at {_hz(center_hz)} Hz ({exc})") from exc
        return grid, alpha


@dataclass(frozen=True, kw_only=True)
class MaterialProfile(_MaterialRecords):
    """One material for each surface tag, including both seat trim choices."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if missing := SURFACE_TAGS - self.surfaces.keys():
            raise ValueError(f"missing surface tags: {', '.join(sorted(missing))}")

    def _extended_tags(self, tags: Sequence[str]) -> tuple[str, ...]:
        """Check the same continuous-layer selection for area estimates and early paths."""
        if isinstance(tags, (str, bytes)) or not isinstance(tags, Sequence):
            raise ValueError("extended_reaction_tags must be a sequence of surface tags")
        if not tags:
            return ()
        selected = self.exposed_tags(tags)
        if len(selected) != len(tags):
            raise ValueError("duplicate surface in extended_reaction_tags")
        for tag in selected:
            if not self.surfaces[tag].supports_extended_reaction:
                raise ValueError(f"{tag}: {_EXTENDED_ERROR}")
        return tuple(selected)

    def absorption_areas(
        self,
        area_by_tag_m2: Mapping[str, float],
        frequencies_hz: ArrayLike,
        *,
        air: Air = Air(),
        extended_reaction_tags: Sequence[str] = (),
    ) -> dict[str, NDArray[np.float64]]:
        """Equivalent absorption area in m², using local reaction unless a tag is selected."""
        if not isinstance(area_by_tag_m2, Mapping):
            raise ValueError("area_by_tag_m2 must map exposed tags to positive areas")
        grid = _frequency_grid(frequencies_hz)
        selected = self._extended_tags(extended_reaction_tags)
        for tag in selected:
            if tag not in area_by_tag_m2:
                raise ValueError(f"{tag}: extended reaction requires an exposed surface area")
        contributions = {}
        for tag in self.exposed_tags(area_by_tag_m2):
            area = _positive(f"{tag} area in m²", area_by_tag_m2[tag])
            self.check_source_bands(tag, grid, include_scattering=False)
            try:
                alpha = self.surfaces[tag].diffuse_absorption(
                    grid, air=air, extended_reaction=tag in selected
                )
            except ValueError as exc:
                raise ValueError(f"{tag}: {exc}") from exc
            if not np.all((0 <= alpha) & (alpha <= 1)):
                raise ValueError(f"{tag}: diffuse absorption must be finite and in [0, 1]")
            contributions[tag] = area * alpha
        return contributions

    def sample_absorption_area_band(
        self,
        area_by_tag_m2: Mapping[str, float],
        center_hz: float,
        *,
        width: str,
        air: Air = Air(),
        extended_reaction_tags: Sequence[str] = (),
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return Hz and total diffuse absorption area in m² on one shared band grid.

        Use the same octave or third-octave samples as sample_absorption_band.
        Sum at each frequency before looking for extrema across the band.
        """
        grid = _absorption_band_grid(center_hz, width)
        areas = self.absorption_areas(
            area_by_tag_m2, grid, air=air, extended_reaction_tags=extended_reaction_tags
        )
        with np.errstate(over="ignore"):
            total = np.sum(list(areas.values()), axis=0)
        if not np.all(np.isfinite(total)):
            raise ValueError("total absorption area must be finite")
        return grid, total

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "MaterialProfile":
        """Validate a decoded JSON profile, including one saved in RIR metadata."""
        return _read_records(data, MaterialProfile)

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh JSON-compatible profile, including the backing model type."""
        sources = {}
        for key, source in self.sources.items():
            fields = asdict(source)
            if source.frequency_range_hz is None:
                del fields["frequency_range_hz"]
            else:
                fields["frequency_range_hz"] = list(source.frequency_range_hz)
            sources[key] = fields
        return {
            "sources": sources,
            "surfaces": {
                tag: {
                    "model": _model_dict(spec.model),
                    "scattering": spec.scattering,
                    "model_source": spec.model_source,
                    "scattering_source": spec.scattering_source,
                    **({"backing_source": spec.backing_source} if spec.backing_source else {}),
                }
                for tag, spec in self.surfaces.items()
            },
        }


def partitioned_absorption_area(
    tag: str,
    area_m2: float,
    frequencies_hz: ArrayLike,
    *,
    patches: Sequence[tuple[float, MaterialProfile]],
    air: Air = Air(),
    extended_reaction: bool = False,
) -> NDArray[np.float64]:
    """Equivalent absorption area in m² under equal diffuse flux on independent patches.

    Each (area fraction, profile) uses the same tag. Positive fractions must
    sum to one within 1e-12. Combine energy losses before scattering.
    """
    if not isinstance(tag, str) or tag not in SURFACE_TAGS:
        raise ValueError(f"unknown surface tag {tag!r}")
    area = _positive(f"{tag} area in m²", area_m2)
    grid = _frequency_grid(frequencies_hz)
    if type(extended_reaction) is not bool:
        raise ValueError("extended_reaction must be a boolean")
    if isinstance(patches, (str, bytes)) or not isinstance(patches, Sequence) or not patches:
        raise ValueError("patches must be a nonempty sequence of (fraction, profile) pairs")
    parts = []
    for i, pair in enumerate(patches, 1):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"patch {i} requires a (fraction, profile) pair")
        fraction = _positive(f"patch {i} area fraction", pair[0])
        if fraction > 1:
            raise ValueError(f"patch {i} area fraction must be at most 1")
        if not isinstance(pair[1], MaterialProfile):
            raise ValueError(f"patch {i} requires a MaterialProfile")
        parts.append((fraction, pair[1]))
    total = fsum(fraction for fraction, _ in parts)
    if abs(total - 1) > 1e-12:
        raise ValueError(f"{tag} area fractions must sum to 1, got {total}")

    selected = (tag,) if extended_reaction else ()
    loss = np.zeros_like(grid)
    for i, (fraction, profile) in enumerate(parts, 1):
        try:
            unit = profile.absorption_areas(
                {tag: 1.0}, grid, air=air, extended_reaction_tags=selected
            )
        except ValueError as exc:
            raise ValueError(f"patch {i}: {exc}") from exc
        loss += fraction * unit[tag]
    return area * (loss / total)


def _model_dict(model: Boundary) -> dict[str, Any]:
    kind = _model_kind(model)
    values = asdict(model)
    if isinstance(model, Facing):
        if type(model.backing) is RigidAirGap:
            values["backing"]["type"] = "rigid_air_gap"
        else:
            values["backing"] = _model_dict(model.backing)
    elif isinstance(model, PorousStack):
        if model.termination is None:
            del values["termination"]
        else:
            values["termination"] = _model_dict(model.termination)
        values["layers"] = [_layer_dict(layer) for layer in model.layers]
    elif isinstance(model, PassiveImpedance):
        values["branches"] = [list(row) for row in model.branches]
        values["frequency_range_hz"] = list(model.frequency_range_hz)
    return {"type": kind, **values}


def _object(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _layer_dict(layer: StackLayer) -> dict[str, Any]:
    for name, cls in _INTERNAL.items():
        if type(layer) is cls:
            return {"type": name, **asdict(layer)}
    return _model_dict(layer)


def _read_layer(data: object) -> StackLayer:
    # Internal elements have no termination and cannot stand alone as boundaries.
    fields = _object(data, "layer").copy()
    kind = fields.pop("type", None)
    if isinstance(kind, str) and kind in _INTERNAL:
        return _INTERNAL[kind](**fields)
    cls = _MODELS.get(kind) if isinstance(kind, str) else None
    if cls is None or not issubclass(cls, PorousLayer):
        raise ValueError(
            "stack layers must be miki, jca, jcal, air_layer, limp_sheet or resistive_sheet"
        )
    return cls(**fields)


def _read_model(data: object, *, backing: bool = False) -> Boundary:
    values = _object(data, "model").copy()
    kind = values.pop("type", None)
    if not isinstance(kind, str) or kind not in _MODELS:
        raise ValueError(f"unknown model type {kind!r}")
    cls = _MODELS[kind]
    if backing and not issubclass(cls, FacingBacking):
        raise ValueError(
            "facing backing must be miki, jca, jcal, porous_stack, passive_impedance "
            "or (for a permeable textile) rigid_air_gap"
        )
    if issubclass(cls, Facing):
        load = _object(values.get("backing"), "backing")
        if load.get("type") == "rigid_air_gap":
            fields = load.copy()
            del fields["type"]
            values["backing"] = RigidAirGap(**fields)
        else:
            values["backing"] = _read_model(load, backing=True)
    elif cls is PorousStack:
        layers = values.get("layers")
        if not isinstance(layers, list):
            raise ValueError("layers must be a JSON array")
        values["layers"] = tuple(_read_layer(item) for item in layers)
        if "termination" in values:
            load = _object(values["termination"], "termination").copy()
            kind = load.pop("type", None)
            if kind not in ("passive_impedance", "mass_law_panel"):
                raise ValueError("stack termination must be passive_impedance or mass_law_panel")
            values["termination"] = _MODELS[kind](**load)
    return cls(**values)


def load_material_profile(path: str | Path) -> MaterialProfile:
    """Read a UTF-8 JSON material profile and validate every tag and source reference."""
    return _parse_records(Path(path).read_bytes(), MaterialProfile)


_Records = TypeVar("_Records", bound=_MaterialRecords)


def _parse_records(payload: bytes, cls: type[_Records]) -> _Records:
    raw = json.loads(payload.decode("utf-8"), object_pairs_hook=unique_fields)
    return _read_records(raw, cls)


def _load_donor(path: str | Path, selected: set[str]) -> _MaterialRecords:
    """A smaller file must supply exactly the requested tags, with no implicit inheritance."""
    records = _parse_records(Path(path).read_bytes(), _MaterialRecords)
    tags = records.surfaces.keys()
    if tags != SURFACE_TAGS:
        if missing := selected - tags:
            raise ValueError(f"missing selected surface tags: {', '.join(sorted(missing))}")
        if extra := tags - selected:
            raise ValueError(f"unselected surface tags: {', '.join(sorted(extra))}")
    return records


def _read_records(data: object, cls: type[_Records]) -> _Records:
    raw = _object(data, "profile")
    if raw.keys() != {"sources", "surfaces"}:
        raise ValueError("profile must contain exactly sources and surfaces")

    sources = {}
    for key, data in _object(raw["sources"], "sources").items():
        try:
            fields = _object(data, "source")
            if "frequency_range_hz" in fields and fields["frequency_range_hz"] is None:
                raise ValueError("omit frequency_range_hz or specify two endpoints")
            sources[key] = MaterialSource(**fields)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"sources.{key}: {exc}") from exc

    surfaces = {}
    for tag, data in _object(raw["surfaces"], "surfaces").items():
        try:
            fields = _object(data, "surface").copy()
            model = _read_model(fields.pop("model", None))
            if "backing_source" in fields and fields["backing_source"] is None:
                raise ValueError("omit backing_source or specify a source ID")
            surfaces[tag] = MaterialSpec(model=model, **fields)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"surfaces.{tag}: {exc}") from exc
    return cls(sources=sources, surfaces=surfaces)
