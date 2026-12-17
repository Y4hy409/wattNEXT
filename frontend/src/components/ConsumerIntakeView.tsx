import { useState } from "react";
import { AlertTriangle, FileAudio, Send, Sparkles } from "lucide-react";
import { api } from "../api";
import type {
  ComplaintDetail,
  ComplaintIntakePayload,
  JurisdictionRow,
  LanguageHint,
  SttResponse,
} from "../types";

interface Props {
  jurisdictions: JurisdictionRow[];
  samples: { label: string; payload: ComplaintIntakePayload }[];
  onCreated: (detail: ComplaintDetail) => void;
}

export function ConsumerIntakeView({ jurisdictions, samples, onCreated }: Props) {
  const [sourceChannel, setSourceChannel] = useState("Web Portal");
  const [intakeMode, setIntakeMode] = useState<ComplaintIntakePayload["intake_mode"]>("web_form");
  const [consumerCategory, setConsumerCategory] = useState("DOM_OTH");
  const [segment, setSegment] = useState<"URBAN" | "RURAL">("URBAN");
  const [languageHint, setLanguageHint] = useState<LanguageHint>("english");
  const [narrative, setNarrative] = useState("");
  const [locationText, setLocationText] = useState("");
  const [selectedSection, setSelectedSection] = useState("");
  const [agentId, setAgentId] = useState("");
  const [sttInfo, setSttInfo] = useState<SttResponse | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [created, setCreated] = useState<ComplaintDetail | null>(null);

  const selectedJur = jurisdictions.find((j) => j.section_name === selectedSection);

  function loadSample(idx: number) {
    const sample = samples[idx];
    if (!sample) return;
    const p = sample.payload;
    setSourceChannel(p.source_channel);
    setIntakeMode(p.intake_mode);
    setConsumerCategory(p.consumer_category);
    setSegment(p.segment_rural_urban);
    setLanguageHint(p.language_hint);
    setNarrative(p.raw_narrative || "");
    setLocationText(p.reported_location_text || "");
    setSelectedSection(p.reported_section || "");
    setAgentId(p.attending_agent_id || "");
    setSttInfo(null);
    setError(null);
  }

  async function handleAudioUpload(file: File | null) {
    if (!file) return;
    setError(null);
    try {
      const res = await api.transcribeAudio(file, languageHint);
      setSttInfo(res);
      setIntakeMode("voice_upload");
      if (res.raw_transcript) {
        setNarrative(res.raw_transcript);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Audio transcription failed");
    }
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      const detail = await api.createComplaint({
        source_channel: sourceChannel,
        intake_mode: intakeMode,
        attending_agent_id: agentId || null,
        capturing_user_id: agentId || "consumer-web",
        consumer_category: consumerCategory,
        segment_rural_urban: segment,
        raw_narrative: narrative || null,
        language_hint: languageHint,
        reported_location_text: locationText || null,
        reported_circle: selectedJur?.circle_name || null,
        reported_division: selectedJur?.division_name || null,
        reported_sub_division: selectedJur?.sub_division_name || null,
        reported_section: selectedJur?.section_name || null,
        stt_used: Boolean(sttInfo),
        stt_model_version: sttInfo?.model_candidate || null,
        stt_confidence: sttInfo?.confidence ?? null,
      });
      setCreated(detail);
      onCreated(detail);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to submit complaint");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Synthetic Demo Presets (Dev Only)</h2>
          <p className="text-xs text-slate-500">
            Load a sample complaint to test safety overlay, Odia/English intake, or structured-only routing.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {samples.map((s, i) => (
            <button
              key={s.label}
              type="button"
              onClick={() => loadSample(i)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {s.label}
            </button>
          ))}
        </div>
      </div>

      <form onSubmit={handleSubmit} className="grid gap-6 rounded-xl border border-slate-200 bg-white p-6 shadow-xs lg:grid-cols-2">
        <div className="space-y-4">
          <h3 className="text-lg font-semibold text-slate-900">Complaint Details</h3>

          <div className="grid grid-cols-2 gap-3">
            <label className="block text-sm">
              <span className="font-medium text-slate-700">Channel</span>
              <select
                value={sourceChannel}
                onChange={(e) => setSourceChannel(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              >
                <option>Web Portal</option>
                <option>Call Centre</option>
                <option>Fuse Call Centre</option>
                <option>IVRS</option>
                <option>Mobile Application</option>
                <option>WhatsApp</option>
              </select>
            </label>

            <label className="block text-sm">
              <span className="font-medium text-slate-700">Intake Mode</span>
              <select
                value={intakeMode}
                onChange={(e) => setIntakeMode(e.target.value as ComplaintIntakePayload["intake_mode"])}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              >
                <option value="web_form">Web Form</option>
                <option value="helpline_live">Helpline Live</option>
                <option value="voice_upload">Voice Upload</option>
                <option value="ivr_transfer">IVR Transfer</option>
                <option value="structured_import">Structured Import</option>
              </select>
            </label>
          </div>

          <div className="grid grid-cols-3 gap-3">
            <label className="block text-sm">
              <span className="font-medium text-slate-700">Segment</span>
              <select
                value={segment}
                onChange={(e) => setSegment(e.target.value as "URBAN" | "RURAL")}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              >
                <option value="URBAN">URBAN</option>
                <option value="RURAL">RURAL</option>
              </select>
            </label>

            <label className="block text-sm">
              <span className="font-medium text-slate-700">Tariff Category</span>
              <select
                value={consumerCategory}
                onChange={(e) => setConsumerCategory(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              >
                <option value="DOM_OTH">DOM_OTH</option>
                <option value="LT_GENPRPS">LT_GENPRPS</option>
                <option value="SIP<22KVA">SIP&lt;22KVA</option>
                <option value="LT_ALD_AGR">LT_ALD_AGR</option>
              </select>
            </label>

            <label className="block text-sm">
              <span className="font-medium text-slate-700">Language</span>
              <select
                value={languageHint}
                onChange={(e) => setLanguageHint(e.target.value as LanguageHint)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
              >
                <option value="english">English</option>
                <option value="odia">Odia</option>
                <option value="romanized_odia">Romanized Odia</option>
                <option value="mixed">Mixed</option>
                <option value="unknown">Unknown</option>
              </select>
            </label>
          </div>

          <label className="block text-sm">
            <span className="font-medium text-slate-700">Complaint Description (Optional for Structured Intake)</span>
            <textarea
              rows={4}
              value={narrative}
              onChange={(e) => setNarrative(e.target.value)}
              placeholder="Describe the issue (e.g., 'Aji sakalu current nahi, Badambadi pakhare' or 'Snapped wire near school')..."
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </label>

          <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-3">
            <label className="flex cursor-pointer items-center gap-2 text-xs font-medium text-slate-700">
              <FileAudio className="h-4 w-4 text-indigo-600" />
              <span>Optional Voice Recording Upload (STT Adapter)</span>
              <input
                type="file"
                accept="audio/*"
                className="hidden"
                onChange={(e) => handleAudioUpload(e.target.files?.[0] || null)}
              />
            </label>
            {sttInfo && (
              <p className="mt-2 text-xs text-amber-700">
                [{sttInfo.model_candidate}] {sttInfo.error || "Transcript generated — please verify text above."}
              </p>
            )}
          </div>
        </div>

        <div className="space-y-4">
          <h3 className="text-lg font-semibold text-slate-900">Location & Agent Attribution</h3>

          <label className="block text-sm">
            <span className="font-medium text-slate-700">Landmark / Locality Text</span>
            <input
              type="text"
              value={locationText}
              onChange={(e) => setLocationText(e.target.value)}
              placeholder="e.g., Badambadi Bus Stand, Bidanasi, Rasulgarh"
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </label>

          <label className="block text-sm">
            <span className="font-medium text-slate-700">Official Section (if known)</span>
            <select
              value={selectedSection}
              onChange={(e) => setSelectedSection(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              <option value="">-- Let Location Module / Operator Resolve --</option>
              {jurisdictions.map((j) => (
                <option key={j.jurisdiction_id} value={j.section_name}>
                  {j.section_name} ({j.division_name} / {j.circle_name})
                </option>
              ))}
            </select>
          </label>

          <label className="block text-sm">
            <span className="font-medium text-slate-700">Attending Agent ID (for Helpline / Call Centre)</span>
            <input
              type="text"
              value={agentId}
              onChange={(e) => setAgentId(e.target.value)}
              placeholder="Leave blank if consumer self-service"
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </label>

          {error && <div className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</div>}

          <button
            type="submit"
            disabled={submitting}
            className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
          >
            <Send className="h-4 w-4" />
            {submitting ? "Submitting Complaint..." : "Register Complaint"}
          </button>

          {created && (
            <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-4 text-sm">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-emerald-900">
                  Registered: {created.complaint.complaint_id}
                </span>
                <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-xs font-medium text-emerald-800">
                  {created.complaint.current_status}
                </span>
              </div>
              {created.complaint.safety_flag && (
                <div className="mt-2 flex items-start gap-2 rounded-md bg-red-100 p-2 text-xs text-red-800">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{created.complaint.safety_reason}</span>
                </div>
              )}
              <div className="mt-2 text-xs text-slate-700">
                Office: <strong>{created.complaint.assigned_office || "Pending"}</strong> | Category:{" "}
                <strong>{created.complaint.final_complaint_type || "Needs Operator Review"}</strong>
              </div>
            </div>
          )}
        </div>
      </form>
    </div>
  );
}
