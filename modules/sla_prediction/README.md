# SLA & Resolution-Time Prediction Module (Owner: Kameshwar S)

> **Boundary Note:** This directory is reserved for **Kameshwar S**'s independent Resolution-Time Estimate & SLA-Risk implementation.

## Integration Contract
The FastAPI backend (`backend/app/adapters/module_adapters.py`) looks for an optional entry point:
`modules.sla_prediction.inference.predict_sla(payload: dict) -> dict`

See [shared/contracts.py](../../shared/contracts.py) (`SlaPredictionInput` and `SlaPredictionOutput`) for the exact schema expected by the integration pipeline.
