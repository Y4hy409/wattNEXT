# Data Directory Notes

- **Do NOT place or commit raw challenge dataset files (`statement_6/`) inside git.**
- The official challenge dataset (`statement_6/`) stays strictly local and is excluded via `.gitignore`.
- `synthetic_samples/` contains **clearly labelled synthetic development records** only (used for UI walkthroughs, API contract verification, and automated tests). They must never be reported as real-world utility metrics.
