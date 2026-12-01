# Development notes

This repository is intended to remain small and reviewable.

- Put reusable logic in `src/pce_powerflow/`.
- Use notebooks for analysis and communication, not hidden core logic.
- Keep random seeds explicit.
- Separate training/experimental-design samples from independent validation samples.
- Do not commit generated benchmark data or large Monte Carlo outputs.
- Every final plot should be reproducible from scripts or notebooks in the repository.
