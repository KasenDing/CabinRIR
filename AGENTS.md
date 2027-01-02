# AGENTS.md — Engineering & Context Guide for CabinRIR

This document is the canonical operating manual for AI coding agents and human contributors working on **CabinRIR**. Read this file and the relevant specification documents in `docs/` before designing features, modifying schemas, or writing solver/geometry code.

## 1. Project Mission

Build a **reproducible, permissively licensed (MIT), parametric automotive cabin RIR simulation framework** that produces physically grounded multi-channel impulse responses for:

- Multi-speaker automotive audio systems (door woofers, dashboard tweeters, headrest/rear speakers).
- Multi-microphone vehicle arrays (overhead console, A-pillar, mirror, seat-integrated).
- Arbitrary in-cabin devices (dashboard-mounted smartphones, handheld devices, lap/console placements) and human talkers with realistic **seat, headrest, and occupant occlusion and diffraction**.

## 2. Context Map (Read Before Coding)

Start with the [current milestone and open work](docs/ROADMAP.md#current-milestone). Follow the linked issue for scope and evidence. Before architectural or numerical changes, read the relevant specification and [design decisions](docs/adr/).

| Question | Where to look |
| --- | --- |
| What is the goal? | [Physical problem](docs/PROBLEM_STATEMENT.md) and [release goals](docs/VISION_AND_MASTER_PLAN.md) |
| Where is the implementation? | [Modules, contracts and tests](docs/ARCHITECTURE.md#1-end-to-end-pipeline) and [coordinate frame](docs/adr/0002-cabin-coordinate-frame.md) |
| Which assumptions apply? | [Cabin geometry](docs/specs/parametric_cabin_spec.md), [materials](docs/specs/material_impedance_spec.md), [early paths](docs/specs/early_reflections.md), [crossover](docs/specs/crossover.md) and [array format](docs/specs/rir_tensor.md) |
| How do I reproduce a result? | [Completed checks](docs/COMPLETED_CHECKS.md), [active and archived commands](scripts/README.md) and [external licenses](docs/context/ECOSYSTEM_SURVEY.md) |
| How do I hand over a change? | [Local checks](CONTRIBUTING.md#local-checks), [where to record results](CONTRIBUTING.md#where-to-record-a-change) and the [PR checklist](.github/PULL_REQUEST_TEMPLATE.md) |

## 3. Non-Negotiable Physical & Engineering Invariants

Every PR, script, and agent-generated module must preserve these invariants:

1. **SI Units Everywhere**: All lengths in meters (`m`), frequencies in Hertz (`Hz`), time in seconds (`s`), flow resistivity in `Pa·s/m²` (`N·s/m⁴`), density in `kg/m³`, speed of sound default `c0 = 343.0 m/s` (configurable for cabin temperature).
2. **Standardized Cabin Coordinate Frame**:
   - Origin `(0, 0, 0)`: Centerline of the cabin floor directly beneath the front windshield base / firewall intersection.
   - `+X`: Rearward (from firewall toward rear glass / cargo bay).
   - `+Y`: Vehicle right as seen facing forward (a left-hand-drive driver sits at negative Y).
   - `+Z`: Upward (from floor pan toward headliner).
   - All exported meshes, source/receiver positions, and orientation vectors must strictly adhere to this right-handed frame.
3. **Watertight Manifold Cavity & Minimum Feature Size**:
   - Every generated cabin geometry exported for wave solvers must be a **closed, watertight, manifold surface** with consistent inward-facing acoustic cavity normals.
   - Apply `c0 / (4 * target_transition_hz)` to resolved features and air gaps. At 343 m/s the floor is 0.06125 m at 1.4 kHz and 0.030625 m at 2.8 kHz. Check the solver's CFL condition separately.
4. **Causal Surface Impedance Modeling**:
   - Never invert scalar absorption α(*f*) directly into unconstrained complex impedance *Z*<sub>n</sub>(*f*) for wave-domain simulations.
   - Always parameterize porous and layered boundaries through causal physical models (Miki / JCA / passive pole-residue vector fitting) or verified measured complex impedance curves.
5. **Deterministic Reproducibility**:
   - Every procedural geometry generator, material domain randomizer, and stochastic ray-tracing call must accept an explicit integer `seed` and produce bit-reproducible or statistically identical outputs across runs.
6. **Acoustic Reciprocity Convention**:
   - Explicitly document and test whether a solver pass runs forward (`source -> receiver`) or reciprocal (`receiver -> source`), and never silently apply point-monopole reciprocity across directional transducers without accounting for directivity transfer functions.
7. **Strict License Hygiene**:
   - Core repository code must remain compatible with **MIT**.
   - **Do NOT** vendor or link AGPL-3.0 code (e.g., `gpuRIR`), CC-BY-NC binaries/datasets (e.g., `RLR-Audio-Propagation`, `ShapeNetCore`), or commercial 3D assets with `No AI` / `Editorial Only` clauses (e.g., TurboSquid, CGTrader `No AI`). External validation datasets (e.g., `In-Car McVAMPIRE`, CC-BY-4.0) must be downloaded via user-invoked scripts and never committed to git.

## 4. Package Layout & Conventions

Use the `src/` layout below. Add modules as their functionality lands. Keep phase numbers in the roadmap and use capability names for packages, tests, branches and issues.

```text
src/cabinrir/
├── geometry/       # Parametric CadQuery cabin generator, presets, checks
├── materials/      # Causal Miki/JCA material models, 7-zone JSONs
├── solvers/        # PFFDTD wrapper, high-freq RT adapters, crossover
├── rendering/      # Multi-mic arrays, arbitrary devices, SOFA directivity
├── calibration/    # In-situ RIR metrics (T60, EDT, C50) & inverse fitting
└── augmentation/   # Optional AEC nonlinearity & multi-speed noise
tests/              # Unit, manifold, reciprocity, and physics tests
configs/            # YAML/JSON vehicle presets and material libraries
scripts/            # Active checks, examples and external dataset downloaders
scripts/archive/    # Standalone replays of fixed experiments and reference datasets
```

### Coding Standards

- **Python**: 3.10+ with strict type annotations (`typing` / `dataclasses` or `pydantic` for validated specs).
- **Formatting & Linting**: `ruff` (line length 100, standard import sorting).
- **Testing**: Follow the [local checks](CONTRIBUTING.md#local-checks). Test input validation directly, include watertightness and semantic-tag tests for every generated mesh, and check energy decay and reciprocity for every solver adapter.
- **No Large Binaries in Git**: Do not commit `.wav`, `.h5`, `.sofa`, `.mph`, `.stl`, or large `.obj` files. Store only lightweight specs, schemas, code, and small documentation figures.

## 5. Workflow for Agents & Contributors

1. **Scope Before Editing**: Check `docs/ROADMAP.md` and open GitHub Issues before starting work. If an architectural trade-off arises, document it as a new ADR under `docs/adr/NNNN-short-title.md`.
2. **Keep Docs & Code in Sync**: Any change to cabin parameters, semantic material tags, coordinate conventions, or RIR output schemas must update the corresponding file in `docs/specs/` in the same PR. When a PR meets an acceptance check, update the [roadmap](docs/ROADMAP.md#current-milestone) and cite the verification in the PR. When the milestone is complete, replace it with the next deliverable and its checks.
3. **Commit & PR Discipline**: Use Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`) and complete the checklist in `.github/PULL_REQUEST_TEMPLATE.md`.
4. **Honest Reporting**: Never fabricate benchmark numbers, measured absorption curves, or validation metrics. Distinguish clearly between analytical estimates, simulated results, and real-vehicle measurements.
