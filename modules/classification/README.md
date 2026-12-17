# Classification Module (Owner: Kavi Priya J)

> **Boundary Note:** This directory is reserved for **Kavi Priya J**'s independent Complaint Classification implementation.

## Integration Contract
The FastAPI backend (`backend/app/adapters/module_adapters.py`) looks for an optional entry point:
`modules.classification.inference.predict_complaint(payload: dict) -> dict`

See [shared/contracts.py](../../shared/contracts.py) (`ClassificationInput` and `ClassificationOutput`) for the exact schema expected by the integration pipeline.
