import { useState } from "react";
import { History, Search } from "lucide-react";
import { api } from "../api";
import type { ComplaintDetail } from "../types";

interface Props {
  detail: ComplaintDetail | null;
  onLoaded: (detail: ComplaintDetail) => void;
}

export function TicketTrackerView({ detail, onLoaded }: Props) {
  const [queryId, setQueryId] = useState(detail?.complaint.complaint_id || "");
  const [error, setError] = useState<string | null>(null);

  async function handleSearch(e: React.FormEvent) {
    e.preventDefault();
    if (!queryId.trim()) return;
    setError(null);
    try {
      const res = await api.getComplaint(queryId.trim());
      onLoaded(res);
    } catch {
      setError(`Complaint "${queryId}" not found.`);
    }
  }

  const c = detail?.complaint;
  const pred = detail?.latest_prediction;

  return (
    <div className="space-y-6">
      <form onSubmit={handleSearch} className="flex gap-2 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <input
          value={queryId}
          onChange={(e) => setQueryId(e.target.value)}
          placeholder="Enter Complaint ID (e.g., WN-20261217-...)"
          className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm"
        />
        <button
          type="submit"
          className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700"
        >
          <Search className="h-4 w-4" />
          Track Ticket
        </button>
      </form>

      {error && <div className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</div>}

      {c && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="space-y-3 rounded-xl border border-slate-200 bg-white p-5 shadow-xs text-sm">
            <h3 className="font-mono text-base font-bold text-slate-900">{c.complaint_id}</h3>
            <dl className="grid grid-cols-2 gap-2 text-xs">
              <dt className="text-slate-500">Status</dt>
              <dd className="font-semibold">{c.current_status}</dd>
              <dt className="text-slate-500">Category</dt>
              <dd>{c.final_complaint_type || "Pending Operator Review"}</dd>
              <dt className="text-slate-500">Assigned Office</dt>
              <dd>{c.assigned_office || "Pending"}</dd>
              <dt className="text-slate-500">SLA Deadline</dt>
              <dd>{c.sla_deadline ? new Date(c.sla_deadline).toLocaleString() : "Rule Pending"}</dd>
              <dt className="text-slate-500">Jurisdiction</dt>
              <dd>
                {c.final_jurisdiction_json?.section || c.reported_section || "Unresolved"} (
                {c.final_jurisdiction_json?.division || c.reported_division || "-"})
              </dd>
              <dt className="text-slate-500">Raw Narrative</dt>
              <dd>{c.raw_narrative || "(Structured intake only)"}</dd>
              <dt className="text-slate-500">Corrected Narrative</dt>
              <dd>{c.corrected_narrative || "-"}</dd>
            </dl>
            {pred && (
              <div className="rounded-lg bg-slate-50 p-3 text-xs text-slate-700">
                <p className="font-semibold">Latest Advisory Module Versions</p>
                <p>Classification: {pred.classification_model_version}</p>
                <p>Location: {pred.location_reference_version}</p>
                <p>SLA: {pred.sla_model_version}</p>
              </div>
            )}
          </div>

          <div className="space-y-3 rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="flex items-center gap-2">
              <History className="h-4 w-4 text-indigo-600" />
              <h3 className="text-base font-semibold text-slate-900">Append-Only Audit Trail</h3>
            </div>
            <div className="space-y-2">
              {detail.audit_log.map((a) => (
                <div key={a.audit_id} className="rounded-lg border border-slate-100 bg-slate-50 p-3 text-xs">
                  <div className="flex items-center justify-between font-semibold text-slate-900">
                    <span>{a.action_type}</span>
                    <span className="text-slate-500">{new Date(a.created_at).toLocaleString()}</span>
                  </div>
                  <p className="mt-0.5 text-slate-600">
                    Actor: {a.actor_id} ({a.actor_role}) — {a.reason}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
