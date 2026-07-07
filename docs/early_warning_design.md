# Early Warning Design

The prototype processes DAS windows sequentially.

1. Load a DASRecord.
2. Create overlapping windows.
3. Extract statistical and spectral features.
4. Estimate class probabilities from a trained ML model or fallback heuristic.
5. Maintain rolling risk history.
6. Alert only when risk persists across multiple windows.
7. Apply hysteresis and cooldown to reduce duplicate and single-spike alerts.

Severity levels:

- NORMAL: below action threshold.
- WATCH: elevated probability with persistence.
- WARNING: high probability with persistence.
- CRITICAL: very high probability with persistence.

This is a research prototype, not an operational life-safety system.
