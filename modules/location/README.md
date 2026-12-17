# Location & Jurisdiction Module (Owner: Noel Joshua F)

> **Boundary Note:** This directory is reserved for **Noel Joshua F**'s independent Location, Landmark Matching & Jurisdiction Resolution implementation.

## Integration Contract
The FastAPI backend (`backend/app/adapters/module_adapters.py`) looks for an optional entry point:
`modules.location.inference.resolve_location(payload: dict) -> dict`

See [shared/contracts.py](../../shared/contracts.py) (`LocationInput` and `LocationOutput`) for the exact schema expected by the integration pipeline.
