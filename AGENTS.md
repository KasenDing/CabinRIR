# AGENTS.md — Engineering & Context Guide for CabinRIR

This document is the canonical operating manual for AI coding agents and human contributors working on **CabinRIR**. Read this file and the relevant specification documents in `docs/` before designing features, modifying schemas, or writing solver/geometry code.

---

## 1. Project Mission

Build a **reproducible, permissively licensed (MIT), parametric automotive cabin RIR simulation framework** that produces physically grounded multi-channel impulse responses for:
- Multi-speaker automotive audio systems (door woofers, dashboard tweeters, headrest/rear speakers).
- Multi-microphone vehicle arrays (overhead console, A-pillar, mirror, seat-integrated).
- Arbitrary in-cabin devices (dashboard-mounted smartphones, handheld devices, lap/console placements) and human talkers with realistic **seat, headrest, and occupant occlusion and diffraction**.

---

## 2. Context Map (Read Before Coding)

Always load the relevant source-of-truth document before making architectural or numerical changes:

| Topic | Source of Truth |
| :--- | :--- |
| Why this project exists & physical failure modes | `docs/PROBLEM_STATEMENT.md` |
| End-to-end architecture, coordinate frame, data contracts | `docs/ARCHITECTURE.md` |
| Phased delivery plan & acceptance criteria | `docs/ROADMAP.md` |
| Vehicle parameters, 6 body presets, watertight mesh rules | `docs/specs/parametric_cabin_spec.md` |
| 7-zone automotive materials, Miki/JCA bounds, calibration | `docs/specs/material_impedance_spec.md` |
| Survey of open solvers, public datasets, and license boundaries | `docs/context/ECOSYSTEM_SURVEY.md` |
| Key architectural decisions and rationale | `docs/adr/0001-hybrid-wave-ga-and-parametric-cabin.md` |

---

## 3. Non-Negotiable Physical & Engineering Invariants

Every PR, script, and agent-generated module must preserve these invariants:

1. **SI Units Everywhere**: All lengths in meters (`m`), frequencies in Hertz (`Hz`), time in seconds (`s`), flow resistivity in `Pa*s/m^2` (`N*s/m^4`), density in `kg/m^3`, speed of sound default `c0 = 343.0 m/s` (configurable for cabin temperature).
2. **Standardized Cabin Coordinate Frame**:
   - Origin `(0, 0, 0)`: Centerline of the cabin floor directly beneath the front windshield base / firewall intersection.
   - `+X`: Rearward (from firewall toward rear glass / cargo bay).
   - `+Y`: Leftward (toward the driver's left side in LHD vehicles; right-hand rule).
   - `+Z`: Upward (from floor pan toward headliner).
   - All exported meshes, source/receiver positions, and orientation vectors must strictly adhere to this right-handed frame.
3. **Watertight Manifold Cavity & CFL Feature Floor**:
   - Every generated cabin geometry exported for wave solvers must be a **closed, watertight, manifold surface** with consistent inward-facing acoustic cavity normals.
   - Minimum geometric feature size and air gaps must respect the target transition frequency rule ($\ge \lambda_{\text{trans}} / 4$, e.g., $\ge 0.05\text{ m}$ at $1.4\text{ kHz}$ or $\ge 0.025\text{ m}$ at $2.8\text{ kHz}$) so sliver triangles never collapse explicit time-domain CFL steps.
4. **Causal Surface Impedance Modeling**:
   - Never invert scalar absorption $\alpha(f)$ directly into unconstrained complex impedance $Z_n(f)$ for wave-domain simulations.
   - Always parameterize porous and layered boundaries through causal physical models (Miki / JCA / passive pole-residue vector fitting) or verified measured complex impedance curves.
5. **Deterministic Reproducibility**:
   - Every procedural geometry generator, material domain randomizer, and stochastic ray-tracing call must accept an explicit integer `seed` and produce bit-reproducible or statistically identical outputs across runs.
6. **Acoustic Reciprocity Convention**:
   - Explicitly document and test whether a solver pass runs forward (`source -> receiver`) or reciprocal (`receiver -> source`), and never silently apply point-monopole reciprocity across directional transducers without accounting for directivity transfer functions.
7. **Strict License Hygiene**:
   - Core repository code must remain compatible with **MIT**.
   - **Do NOT** vendor or link AGPL-3.0 code (e.g., `gpuRIR`), CC-BY-NC binaries/datasets (e.g., `RLR-Audio-Propagation`, `ShapeNetCore`), or commercial 3D assets with `No AI` / `Editorial Only` clauses (e.g., TurboSquid, CGTrader `No AI`). External validation datasets (e.g., `In-Car McVAMPIRE`, CC-BY-4.0) must be downloaded via user-invoked scripts and never committed to git.

---

## 4. Planned Package Layout & Conventions

When implementation begins (Phase 1+), follow a clean `src/` layout:

```text
src/cabinrir/
├── geometry/       # Parametric CadQuery cabin generator, presets, watertight checks
├── materials/      # Causal Miki/JCA material models, 7-zone JSONs, randomizer
├── solvers/        # PFFDTD wrapper, high-freq RT adapters (AcoustiX / pyroomacoustics), crossover
├── rendering/      # Multi-mic arrays, arbitrary devices, SOFA directivity, reciprocity
├── calibration/    # In-situ RIR metrics (T60, EDT, C50, modal error) & inverse fitting
└── augmentation/   # Optional AEC loudspeaker nonlinearity & multi-speed noise pipelines
tests/              # Unit, geometry-manifold, reciprocity, and physics regression tests
configs/            # YAML/JSON vehicle presets and material libraries
scripts/            # CLI entry points and external dataset downloaders
```

### Coding Standards
- **Python**: 3.10+ with strict type annotations (`typing` / `dataclasses` or `pydantic` for validated specs).
- **Formatting & Linting**: `ruff` (line length 100, standard import sorting).
- **Testing**: `pytest`; every geometry feature must include a watertightness & semantic-tag test; every solver adapter must include an energy-decay / reciprocity sanity test.
- **No Large Binaries in Git**: Do not commit `.wav`, `.h5`, `.sofa`, `.mph`, `.stl`, or large `.obj` files. Store only lightweight specs, schemas, code, and small documentation figures.

---

## 5. Workflow for Agents & Contributors

1. **Scope Before Editing**: Check `docs/ROADMAP.md` and open GitHub Issues before starting work. If an architectural trade-off arises, document it as a new ADR under `docs/adr/NNNN-short-title.md`.
2. **Keep Docs & Code in Sync**: Any change to cabin parameters, semantic material tags, coordinate conventions, or RIR output schemas must update the corresponding file in `docs/specs/` in the same PR.
3. **Commit & PR Discipline**: Use Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`) and complete the checklist in `.github/PULL_REQUEST_TEMPLATE.md`.
4. **Honest Reporting**: Never fabricate benchmark numbers, measured absorption curves, or validation metrics. Distinguish clearly between analytical estimates, simulated results, and real-vehicle measurements.
