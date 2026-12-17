import { useState } from "react";
import { AlertTriangle, CheckCircle2, Edit3, UserCheck } from "lucide-react";
import { api } from "../api";
import type { ComplaintDetail, ComplaintRecord } from "../types";

interface Props {
  complaints: ComplaintRecord[];
  selectedDetail: ComplaintDetail | null;
  onSelect: (id: string) => void;
  onUpdated: (detail: ComplaintDetail) => void;
}

const CATEGORIES = [
  "No Power Supply-Individual",
  "No Power Supply-Area",
  "Supply Issues",
  "Meter Management",
  "Billing Matters",
  "Meter Reading",
  "Emergency",
];

const OFFICES = ["Section Office", "Meter Management Group", "Billing Group"];

export function OperatorConsoleView({ complaints, selectedDetail, onSelect, onUpdated }: Props) {
  const [operatorId, setOperatorId] = useState("OP-104");
  const [operatorName, setOperatorName] = useState("Helpline Desk Agent");
  const [shiftSignedIn, setShiftSignedIn] = useState(false);

  const [transcriptDraft, setTranscriptDraft] = useState("");
  const [categoryDraft, setCategoryDraft] = useState("");
  const [officeDraft, setOfficeDraft] = useState("");
  const [statusDraft, setStatusDraft] = useState("ASSIGNED");
  const [reason, setReason] = useState("Operator verified intake details");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  const current = selectedDetail?.complaint;

  function loadSelected(id: string) {
    setMsg(null);
    onSelect(id);
  }

  async function handleSignIn() {
    await api.startOperatorSession({
      operator_id: operatorId,
      operator_name: operatorName,
      shift_name: "Day",
      desk_channel: "Call Centre",
    });
    setShiftSignedIn(true);
    setMsg(`Signed in ${operatorId} for helpline attendance.`);
  }

  async function handleSaveTranscript() {
    if (!current || !transcriptDraft.trim()) return;
    setBusy(true);
    setMsg(null);
    try {
      const updated = await api.correctTranscript(current.complaint_id, {
        corrected_narrative: transcriptDraft,
        operator_id: operatorId,
        reason: "Operator transcript verification",
      });
      onUpdated(updated);
      setMsg("Transcript updated & audit entry appended.");
    } finally {
      setBusy(false);
    }
  }

  async function handleApplyOverride(e: React.FormEvent) {
    e.preventDefault();
    if (!current) return;
    setBusy(true);
    setMsg(null);
    try {
      const updated = await api.reviewComplaint(current.complaint_id, {
        actor_id: operatorId,
        actor_role: "operator",
        final_complaint_type: categoryDraft || current.final_complaint_type,
        assigned_office: officeDraft || current.assigned_office,
        current_status: statusDraft,
        reason,
      });
      onUpdated(updated);
      setMsg("Review saved to immutable audit log.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <div className="flex flex-wrap items-center gap-3">
          <UserCheck className="h-5 w-5 text-indigo-600" />
          <input
            value={operatorId}
            onChange={(e) => setOperatorId(e.target.value)}
            className="w-28 rounded-md border border-slate-300 px-2.5 py-1 text-sm"
            placeholder="OP-104"
          />
          <input
            value={operatorName}
            onChange={(e) => setOperatorName(e.target.value)}
            className="w-48 rounded-md border border-slate-300 px-2.5 py-1 text-sm"
            placeholder="Operator Name"
          />
        </div>
        <button
          type="button"
          onClick={handleSignIn}
          className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${
            shiftSignedIn
              ? "bg-emerald-100 text-emerald-800"
              : "bg-slate-900 text-white hover:bg-slate-800"
          }`}
        >
          {shiftSignedIn ? "Shift Active" : "Record Shift Attendance"}
        </button>
      </div>

      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-2 rounded-xl border border-slate-200 bg-white p-4 shadow-xs lg:col-span-5">
          <h3 className="text-sm font-semibold text-slate-900">Intake Queue ({complaints.length})</h3>
          <div className="max-h-[520px] space-y-2 overflow-y-auto pr-1">
            {complaints.map((c) => (
              <button
                key={c.complaint_id}
                type="button"
                onClick={() => {
                  loadSelected(c.complaint_id);
                  setTranscriptDraft(c.corrected_narrative || c.raw_narrative || "");
                  setCategoryDraft(c.final_complaint_type || "");
                  setOfficeDraft(c.assigned_office || "Section Office");
                  setStatusDraft(c.current_status);
                }}
                className={`w-full rounded-lg border p-3 text-left transition ${
                  current?.complaint_id === c.complaint_id
                    ? "border-indigo-500 bg-indigo-50/50"
                    : "border-slate-200 hover:bg-slate-50"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-semibold text-slate-900">{c.complaint_id}</span>
                  <div className="flex items-center gap-1.5">
                    {c.safety_flag && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-red-100 px-2 py-0.5 text-[11px] font-semibold text-red-700">
                        <AlertTriangle className="h-3 w-3" /> SAFETY
                      </span>
                    )}
                    <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] text-slate-700">
                      {c.current_status}
                    </span>
                  </div>
                </div>
                <p className="mt-1 line-clamp-2 text-xs text-slate-600">
                  {c.corrected_narrative || c.raw_narrative || `Structured intake (${c.reported_section || "No narrative"})`}
                </p>
              </button>
            ))}
          </div>
        </div>

        <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-6 shadow-xs lg:col-span-7">
          {!current ? (
            <p className="text-sm text-slate-500">Select a complaint from the queue to review or edit.</p>
          ) : (
            <>
              <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                <div>
                  <h3 className="font-mono text-base font-bold text-slate-900">{current.complaint_id}</h3>
                  <p className="text-xs text-slate-500">
                    Channel: {current.source_channel} | Mode: {current.intake_mode} | Segment: {current.segment_rural_urban}
                  </p>
                </div>
                {selectedDetail?.latest_prediction && (
                  <span className="rounded-md bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-800">
                    Model: {selectedDetail.latest_prediction.classification_model_version}
                  </span>
                )}
              </div>

              <div className="space-y-2 rounded-lg bg-slate-50 p-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-700">
                    Transcript / Narrative Correction (Original preserved immutably)
                  </span>
                </div>
                <textarea
                  rows={3}
                  value={transcriptDraft}
                  onChange={(e) => setTranscriptDraft(e.target.value)}
                  className="w-full rounded-md border border-slate-300 bg-white p-2 text-sm"
                  placeholder="Enter or correct consumer narrative / STT transcript..."
                />
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleSaveTranscript}
                  className="inline-flex items-center gap-1.5 rounded-md bg-slate-800 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-700"
                >
                  <Edit3 className="h-3.5 w-3.5" />
                  Save Corrected Transcript & Re-run Pipeline
                </button>
              </div>

              <form onSubmit={handleApplyOverride} className="space-y-3">
                <div className="grid grid-cols-3 gap-3">
                  <label className="block text-xs">
                    <span className="font-semibold text-slate-700">Final Category</span>
                    <select
                      value={categoryDraft}
                      onChange={(e) => setCategoryDraft(e.target.value)}
                      className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 text-sm"
                    >
                      <option value="">-- Unassigned --</option>
                      {CATEGORIES.map((cat) => (
                        <option key={cat} value={cat}>{cat}</option>
                      ))}
                    </select>
                  </label>

                  <label className="block text-xs">
                    <span className="font-semibold text-slate-700">Assigned Office</span>
                    <select
                      value={officeDraft}
                      onChange={(e) => setOfficeDraft(e.target.value)}
                      className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 text-sm"
                    >
                      {OFFICES.map((o) => (
                        <option key={o} value={o}>{o}</option>
                      ))}
                    </select>
                  </label>

                  <label className="block text-xs">
                    <span className="font-semibold text-slate-700">Workflow Status</span>
                    <select
                      value={statusDraft}
                      onChange={(e) => setStatusDraft(e.target.value)}
                      className="mt-1 w-full rounded-md border border-slate-300 px-2 py-1.5 text-sm"
                    >
                      <option value="OPEN">OPEN</option>
                      <option value="URGENT_SAFETY_REVIEW">URGENT_SAFETY_REVIEW</option>
                      <option value="ASSIGNED">ASSIGNED</option>
                      <option value="IN_PROGRESS">IN_PROGRESS</option>
                      <option value="CLOSED">CLOSED</option>
                    </select>
                  </label>
                </div>

                <label className="block text-xs">
                  <span className="font-semibold text-slate-700">Override / Verification Reason</span>
                  <input
                    value={reason}
                    onChange={(e) => setReason(e.target.value)}
                    className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm"
                  />
                </label>

                <button
                  type="submit"
                  disabled={busy}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700"
                >
                  <CheckCircle2 className="h-4 w-4" />
                  Confirm & Log Human Review
                </button>
              </form>

              {msg && <p className="text-xs font-medium text-emerald-700">{msg}</p>}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
