import type {
  ComplaintDetail,
  ComplaintIntakePayload,
  ComplaintRecord,
  DashboardSummary,
  Jurisdiction,
  JurisdictionRow,
  SlaRuleRow,
  SttResponse,
} from "./types";

const BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getDashboardSummary: () => request<DashboardSummary>("/api/dashboard/summary"),
  getJurisdictions: (search?: string) =>
    request<{ items: JurisdictionRow[]; count: number }>(
      `/api/reference/jurisdictions${search ? `?search=${encodeURIComponent(search)}` : ""}`
    ),
  getSlaRules: () => request<{ items: SlaRuleRow[]; count: number }>("/api/reference/sla-rules"),
  getSamples: () =>
    request<{ samples: { label: string; payload: ComplaintIntakePayload }[] }>("/api/samples"),
  listComplaints: (params?: { status?: string; safetyOnly?: boolean }) => {
    const qs = new URLSearchParams();
    if (params?.status) qs.set("status", params.status);
    if (params?.safetyOnly) qs.set("safety_only", "true");
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<{ items: ComplaintRecord[]; count: number }>(`/api/complaints${suffix}`);
  },
  getComplaint: (id: string) => request<ComplaintDetail>(`/api/complaints/${encodeURIComponent(id)}`),
  createComplaint: (payload: ComplaintIntakePayload) =>
    request<ComplaintDetail>("/api/complaints", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  correctTranscript: (id: string, body: { corrected_narrative: string; operator_id: string; reason?: string }) =>
    request<ComplaintDetail>(`/api/complaints/${encodeURIComponent(id)}/transcript`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  reviewComplaint: (
    id: string,
    body: {
      actor_id: string;
      actor_role: "operator" | "officer";
      final_complaint_type?: string | null;
      final_complaint_sub_type?: string | null;
      assigned_office?: string | null;
      assigned_officer_id?: string | null;
      current_status?: string | null;
      final_jurisdiction?: Jurisdiction | null;
      reason: string;
    }
  ) =>
    request<ComplaintDetail>(`/api/complaints/${encodeURIComponent(id)}/review`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  transcribeAudio: (file: File, languageHint: string) => {
    const form = new FormData();
    form.append("file", file);
    form.append("language_hint", languageHint);
    return request<SttResponse>("/api/stt/transcribe", { method: "POST", body: form });
  },
  startOperatorSession: (body: {
    operator_id: string;
    operator_name: string;
    shift_name: string;
    desk_channel: string;
  }) =>
    request("/api/operators/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
};
