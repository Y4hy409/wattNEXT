# Speech-to-Text (STT) Adapter (Shared: Kavi model eval / Yahya app integration)

- **Kavi Priya J:** Benchmarks SraVaani 0.5-live, Shruti Odia, and SraVaani 1.0 on helpline audio (WER, latency, Odia/English/mixed accuracy).
- **Mohammed Yahya S:** Application-side audio upload/capture endpoint (`POST /api/stt/transcribe`), operator transcript review/correction UI, and immutable transcript audit log (`PATCH /api/complaints/{id}/transcript`).

If an inference backend is added at `modules.stt.adapter.transcribe_audio(audio_bytes, filename, language_hint)`, the FastAPI backend will automatically invoke it; otherwise, it returns a clear adapter placeholder state requiring manual operator transcription.
