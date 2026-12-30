## Summary
Briefly describe what this PR changes and why.

Related issue(s), if any

## Type of Change
- [ ] Geometry / Parametric cabin generator
- [ ] Materials / Calibration
- [ ] Solver backend / Hybrid crossover
- [ ] Multi-device rendering / Speech ML pipeline
- [ ] Documentation / Specifications / ADR

## Verification Checklist
Describe how you verified the change. Mark unrelated items N/A.

- [ ] Follows the cabin frame (`+X` rearward, `+Y` vehicle right, `+Z` upward) and SI units (`AGENTS.md`)
- [ ] Changed meshes are watertight, face inward, carry semantic tags and respect the minimum feature size ($\ge \lambda_{\text{trans}}/4$)
- [ ] Material models remain physically causal (no unconstrained $\alpha \to Z$ inversion)
- [ ] Updated relevant files in `docs/specs/` or `docs/ARCHITECTURE.md`
- [ ] Confirmed MIT license hygiene (no AGPL, CC-BY-NC, or `No AI` assets introduced)
- [ ] Added or updated unit/regression tests (`pytest`) and linted with `ruff`
