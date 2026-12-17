import { AlertTriangle, Clock, Cpu, ShieldAlert } from "lucide-react";
import type { ComplaintRecord, DashboardSummary, SlaRuleRow } from "../types";

interface Props {
  summary: DashboardSummary | null;
  complaints: ComplaintRecord[];
  slaRules: SlaRuleRow[];
  onInspect: (id: string) => void;
}

export function OfficerDashboardView({ summary, complaints, slaRules, onInspect }: Props) {
  const modules = summary?.modules_plugged_in || {};

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <p className="text-xs font-medium text-slate-500">Total Complaints</p>
          <p className="mt-1 text-2xl font-bold text-slate-900">{summary?.total_complaints ?? 0}</p>
        </div>

        <div className="rounded-xl border border-red-200 bg-red-50 p-4 shadow-xs">
          <div className="flex items-center justify-between">
            <p className="text-xs font-medium text-red-700">Urgent Safety Alerts</p>
            <ShieldAlert className="h-4 w-4 text-red-600" />
          </div>
          <p className="mt-1 text-2xl font-bold text-red-900">{summary?.urgent_safety_alerts ?? 0}</p>
        </div>

        <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 shadow-xs">
          <div className="flex items-center justify-between">
            <p className="text-xs font-medium text-amber-800">High SLA-Risk Open</p>
            <Clock className="h-4 w-4 text-amber-700" />
          </div>
          <p className="mt-1 text-2xl font-bold text-amber-900">{summary?.high_sla_risk_open ?? 0}</p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
          <div className="flex items-center justify-between">
            <p className="text-xs font-medium text-slate-500">Module Adapters</p>
            <Cpu className="h-4 w-4 text-indigo-600" />
          </div>
          <div className="mt-2 flex flex-wrap gap-1">
            {Object.entries(modules).map(([name, ready]) => (
              <span
                key={name}
                className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                  ready ? "bg-emerald-100 text-emerald-800" : "bg-slate-100 text-slate-600"
                }`}
              >
                {name}: {ready ? "LIVE" : "STUB"}
              </span>
            ))}
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="text-base font-semibold text-slate-900">Active DISCOM Grievance Queue</h3>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 text-slate-500">
              <tr>
                <th className="py-2 pr-3">ID</th>
                <th className="py-2 pr-3">Safety</th>
                <th className="py-2 pr-3">Category</th>
                <th className="py-2 pr-3">Office</th>
                <th className="py-2 pr-3">Segment</th>
                <th className="py-2 pr-3">SLA Deadline</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {complaints.map((c) => (
                <tr key={c.complaint_id} className="hover:bg-slate-50">
                  <td className="py-2.5 pr-3 font-mono font-semibold">{c.complaint_id}</td>
                  <td className="py-2.5 pr-3">
                    {c.safety_flag ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-red-100 px-2 py-0.5 font-semibold text-red-700">
                        <AlertTriangle className="h-3 w-3" /> URGENT
                      </span>
                    ) : (
                      <span className="text-slate-400">Normal</span>
                    )}
                  </td>
                  <td className="py-2.5 pr-3">{c.final_complaint_type || c.predicted_category || "Pending Review"}</td>
                  <td className="py-2.5 pr-3">{c.assigned_office || "-"}</td>
                  <td className="py-2.5 pr-3">{c.segment_rural_urban}</td>
                  <td className="py-2.5 pr-3">{c.sla_deadline ? new Date(c.sla_deadline).toLocaleString() : "Rule Pending"}</td>
                  <td className="py-2.5 pr-3">
                    <span className="rounded bg-slate-100 px-2 py-0.5 font-medium">{c.current_status}</span>
                  </td>
                  <td className="py-2.5">
                    <button
                      type="button"
                      onClick={() => onInspect(c.complaint_id)}
                      className="font-semibold text-indigo-600 hover:underline"
                    >
                      Inspect
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="text-base font-semibold text-slate-900">Authoritative OERC / DISCOM SLA Rules ({slaRules.length})</h3>
        <div className="mt-3 grid gap-2 sm:grid-cols-2">
          {slaRules.map((r) => (
            <div key={r.rule_id} className="rounded-lg border border-slate-100 bg-slate-50 p-3 text-xs">
              <div className="flex items-center justify-between font-semibold text-slate-900">
                <span>{r.complaint_type} {r.segment_rural_urban ? `(${r.segment_rural_urban})` : ""}</span>
                <span className="text-indigo-700">{r.specified_period || "N/A"}</span>
              </div>
              <p className="mt-1 text-slate-600">{r.description_of_complaint}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
