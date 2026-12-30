## Summary
Briefly describe what this PR changes and why.

Related issue(s): Closes #

## Type of Change
- [ ] Geometry / Parametric cabin generator
- [ ] Materials / Calibration
- [ ] Solver backend / Hybrid crossover
- [ ] Multi-device rendering / Speech ML pipeline
- [ ] Documentation / Specifications / ADR

## Verification Checklist
- [ ] Follows coordinate system (`+X` rearward, `+Y` leftward, `+Z` upward) and SI units (`AGENTS.md`)
- [ ] Geometry changes verified watertight and respect the CFL minimum-feature floor ($\ge \lambda_{\text{trans}}/4$)
- [ ] Material models remain physically causal (no unconstrained $\alpha \to Z$ inversion)
- [ ] Updated relevant files in `docs/specs/` or `docs/ARCHITECTURE.md`
- [ ] Confirmed MIT license hygiene (no AGPL, CC-BY-NC, or `No AI` assets introduced)
- [ ] Added or updated unit/regression tests (`pytest`) and linted with `ruff`
