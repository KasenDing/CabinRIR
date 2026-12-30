# Contributing to CabinRIR

Thank you for your interest in contributing to **CabinRIR**. Our goal is to build an open, physically grounded, and community-driven automotive cabin acoustic simulation framework that speech researchers, audio engineers, and automotive developers can rely on.

---

## Ways to Contribute

You do not need to write a wave solver to make a high-impact contribution. Welcome contribution areas include:

- **Vehicle Presets & Parametric Geometry**: Adding or refining dimension presets for specific body classes (e.g., compact EV hatchback, 3-row minivan, pickup crew cab) or improving seat/occupant parametric geometry.
- **Acoustic Material Data**: Contributing open-licensed, properly cited absorption or porous-layer parameters (Miki/JCA) for automotive glass, carpets, headliners, fabric/leather seats, and trims.
- **Solver Backends & Adapters**: Integrating or optimizing wrappers for permissively licensed wave solvers (`PFFDTD`, `k-wave-python`, `edg-acoustics`) or ray tracers (`pyroomacoustics`, `AcoustiX`, `Steam Audio`).
- **Validation & Calibration**: Writing objective comparison scripts against public measured datasets (such as `In-Car McVAMPIRE` or `IR64-CAR`) and downstream AEC / beamforming / KWS benchmarks.
- **Documentation & Tutorials**: Improving specs, adding reproducible notebooks, or clarifying physical derivations.

---

## Before You Start

1. Read [AGENTS.md](AGENTS.md) to review the project's **coordinate system**, **SI unit conventions**, **watertight mesh invariants**, and **license hygiene rules**.
2. Browse [docs/ROADMAP.md](docs/ROADMAP.md) and existing [GitHub Issues](../../issues) to avoid duplicate effort.
3. For major architectural changes, open an issue or draft an Architecture Decision Record (`docs/adr/NNNN-title.md`) first so maintainers can align on interfaces early.

---

## Development Workflow

1. **Fork and branch** from `main`:
   - Use descriptive branch names: `feat/sedan-preset`, `fix/watertight-check`, `docs/material-bounds`.
2. **Follow code & documentation standards**:
   - Python 3.10+, type hints on public functions, `ruff` for formatting/linting, and `pytest` for tests.
   - Update `docs/specs/` whenever you modify geometry parameters, semantic surface tags, or material schemas.
   - Never commit large binary datasets (`.wav`, `.h5`, `.stl`, `.obj`, `.sofa`) to the repository.
3. **Commit message convention**:
   - Use [Conventional Commits](https://www.conventionalcommits.org/):
     - `feat(geometry): add 3-row MPV seat layout preset`
     - `fix(materials): enforce Miki validity range check`
     - `docs(specs): document headrest diffraction rules`
     - `test(solvers): add acoustic reciprocity unit test`
4. **Open a Pull Request**:
   - Fill out `.github/PULL_REQUEST_TEMPLATE.md` completely.
   - Reference related issues (`Closes #12`).

---

## License & Data Compliance

All code and documentation contributed to CabinRIR are licensed under the **MIT License**.

- Do **not** submit code copied from AGPL/GPL-only projects or datasets/3D models restricted to non-commercial (`CC-BY-NC`) or `No AI` / `Editorial Only` terms.
- When citing published material parameters or acoustic benchmarks, always include the exact paper title, authors, year, and DOI/URL.
