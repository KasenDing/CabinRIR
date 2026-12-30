"""Load complete, traceable material profiles without importing CAD libraries."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._config import unique_fields
from ..surfaces import SURFACE_TAGS
from .models import (
    Air,
    JCALModel,
    JCAModel,
    LimpMembrane,
    MikiModel,
    PermeableFacing,
    PorousLayer,
    PorousStack,
    ResistiveMaterial,
    _positive,
)

Facing = LimpMembrane | PermeableFacing
Boundary = PorousLayer | PorousStack | Facing | ResistiveMaterial
_MODELS = {
    "miki": MikiModel,
    "jca": JCAModel,
    "jcal": JCALModel,
    "porous_stack": PorousStack,
    "resistive": ResistiveMaterial,
    "limp_membrane": LimpMembrane,
    "permeable_facing": PermeableFacing,
}


def _text(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")


@dataclass(frozen=True, kw_only=True)
class MaterialSource:
    """Origin of the parameters or scattering coefficient, independent of the equations."""

    kind: Literal["illustrative", "literature", "measurement"]
    reference: str
    conditions: str

    def __post_init__(self) -> None:
        if self.kind not in ("illustrative", "literature", "measurement"):
            raise ValueError("kind must be illustrative, literature or measurement")
        _text(self.reference, "reference")
        _text(self.conditions, "conditions")


@dataclass(frozen=True, kw_only=True)
class MaterialSpec:
    """One normal-incidence boundary and its high-frequency scattering fraction."""

    model: Boundary
    scattering: float
    model_source: str
    scattering_source: str
    backing_source: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, Boundary):
            raise ValueError("unsupported boundary model")
        if type(self.scattering) not in (int, float) or not 0.1 <= self.scattering <= 1:
            raise ValueError("scattering must be a number in [0.1, 1]")
        _text(self.model_source, "model_source")
        _text(self.scattering_source, "scattering_source")
        if self.backing_source is not None:
            _text(self.backing_source, "backing_source")
            if not isinstance(self.model, Facing):
                raise ValueError("backing_source requires a limp_membrane or permeable_facing")

    def source_ids(self) -> tuple[str, ...]:
        """The model source covers the entire assembly unless a backing source is given."""
        ids = (self.model_source, self.scattering_source)
        return ids if self.backing_source is None else (*ids, self.backing_source)

    def specular_gain(
        self, f_hz: ArrayLike, *, incidence_cosine: float, air: Air = Air()
    ) -> NDArray[np.complex128]:
        """Complex specular pressure gain for one locally reacting plane-wave reflection."""
        cosine = _positive("incidence_cosine", incidence_cosine)
        if cosine > 1:
            raise ValueError("incidence_cosine must be at most 1")
        if not isinstance(air, Air):
            raise ValueError("air must be an Air instance")
        z0 = _positive("air.z0", air.z0)
        z = self.model.surface_impedance(f_hz, air=air) * cosine
        reflection = (z - z0) / (z + z0)
        # Pressure scales with the square root of the retained specular energy fraction.
        return np.sqrt(1 - self.scattering) * reflection


@dataclass(frozen=True, kw_only=True)
class MaterialProfile:
    """One material for each surface tag, including both seat trim choices."""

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
        if missing := SURFACE_TAGS - self.surfaces.keys():
            raise ValueError(f"missing surface tags: {', '.join(sorted(missing))}")
        if extra := self.surfaces.keys() - SURFACE_TAGS:
            raise ValueError(f"unknown surface tags: {', '.join(sorted(extra))}")
        for tag, spec in self.surfaces.items():
            if not isinstance(spec, MaterialSpec):
                raise ValueError(f"{tag} requires a MaterialSpec")
            if tag == "seat_leather" and not isinstance(spec.model, LimpMembrane):
                raise ValueError("seat_leather requires a limp_membrane over a porous layer")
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

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh JSON-compatible profile, including the backing model type."""
        return {
            "sources": {name: asdict(source) for name, source in self.sources.items()},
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


def _model_dict(model: Boundary) -> dict[str, Any]:
    kind = next(name for name, cls in _MODELS.items() if isinstance(model, cls))
    values = asdict(model)
    if isinstance(model, Facing):
        values["backing"] = _model_dict(model.backing)
    elif isinstance(model, PorousStack):
        values["layers"] = [_model_dict(layer) for layer in model.layers]
    return {"type": kind, **values}


def _object(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _read_model(data: object, *, layer: bool = False) -> Boundary:
    values = _object(data, "model").copy()
    kind = values.pop("type", None)
    if not isinstance(kind, str) or kind not in _MODELS:
        raise ValueError(f"unknown model type {kind!r}")
    if layer and not issubclass(_MODELS[kind], PorousLayer):
        raise ValueError("porous layer or facing backing must be miki, jca or jcal")
    if issubclass(_MODELS[kind], Facing):
        values["backing"] = _read_model(values.get("backing"), layer=True)
    elif _MODELS[kind] is PorousStack:
        layers = values.get("layers")
        if not isinstance(layers, list):
            raise ValueError("layers must be a JSON array")
        values["layers"] = tuple(_read_model(item, layer=True) for item in layers)
    return _MODELS[kind](**values)


def load_material_profile(path: str | Path) -> MaterialProfile:
    """Read a UTF-8 JSON material profile and validate every tag and source reference."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    if _object(raw, "profile").keys() != {"sources", "surfaces"}:
        raise ValueError("profile must contain exactly sources and surfaces")

    sources = {}
    for key, data in _object(raw["sources"], "sources").items():
        try:
            sources[key] = MaterialSource(**_object(data, "source"))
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
    return MaterialProfile(sources=sources, surfaces=surfaces)
