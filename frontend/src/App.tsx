import { useEffect, useState } from "react";
import { Activity, FilePlus2, Headset, SearchCheck, Zap } from "lucide-react";
import { api } from "./api";
import { ConsumerIntakeView } from "./components/ConsumerIntakeView";
import { OfficerDashboardView } from "./components/OfficerDashboardView";
import { OperatorConsoleView } from "./components/OperatorConsoleView";
import { TicketTrackerView } from "./components/TicketTrackerView";
import type {
  ComplaintDetail,
  ComplaintIntakePayload,
  ComplaintRecord,
  DashboardSummary,
  JurisdictionRow,
  SlaRuleRow,
} from "./types";

type Tab = "intake" | "operator" | "officer" | "tracker";

export default function App() {
  const [tab, setTab] = useState<Tab>("intake");
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [complaints, setComplaints] = useState<ComplaintRecord[]>([]);
  const [jurisdictions, setJurisdictions] = useState<JurisdictionRow[]>([]);
  const [slaRules, setSlaRules] = useState<SlaRuleRow[]>([]);
  const [samples, setSamples] = useState<{ label: string; payload: ComplaintIntakePayload }[]>([]);
  const [selectedDetail, setSelectedDetail] = useState<ComplaintDetail | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  async function refreshAll() {
    try {
      const [sum, list, jurs, rules, samp] = await Promise.all([
        api.getDashboardSummary(),
        api.listComplaints(),
        api.getJurisdictions(),
        api.getSlaRules(),
        api.getSamples(),
      ]);
      setSummary(sum);
      setComplaints(list.items);
      setJurisdictions(jurs.items);
      setSlaRules(rules.items);
      setSamples(samp.samples);
      setApiError(null);
    } catch (err) {
      setApiError(err instanceof Error ? err.message : "Backend API unreachable");
    }
  }

  useEffect(() => {
    refreshAll();
  }, []);

  async function selectComplaint(id: string) {
    const detail = await api.getComplaint(id);
    setSelectedDetail(detail);
  }

  const tabs: { id: Tab; label: string; icon: React.ReactNode }[] = [
    { id: "intake", label: "Consumer Intake", icon: <FilePlus2 className="h-4 w-4" /> },
    { id: "operator", label: "Helpline Console", icon: <Headset className="h-4 w-4" /> },
    { id: "officer", label: "DISCOM Officer", icon: <Activity className="h-4 w-4" /> },
    { id: "tracker", label: "Ticket Tracker", icon: <SearchCheck className="h-4 w-4" /> },
  ];

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-600 text-white">
              <Zap className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-slate-900">WattNEXT</h1>
              <p className="text-xs text-slate-500">Consumer Grievance Intelligence System — TPCODL Pilot UI</p>
            </div>
          </div>

          <nav className="flex flex-wrap gap-1.5">
            {tabs.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setTab(t.id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition ${
                  tab === t.id
                    ? "bg-indigo-600 text-white shadow-xs"
                    : "text-slate-600 hover:bg-slate-100"
                }`}
              >
                {t.icon}
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {apiError && (
          <div className="mb-4 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
            Backend notice: {apiError}. Start FastAPI with{" "}
            <code className="font-mono">uvicorn backend.app.main:app --reload</code>.
          </div>
        )}

        {tab === "intake" && (
          <ConsumerIntakeView
            jurisdictions={jurisdictions}
            samples={samples}
            onCreated={(detail) => {
              setSelectedDetail(detail);
              refreshAll();
            }}
          />
        )}

        {tab === "operator" && (
          <OperatorConsoleView
            complaints={complaints}
            selectedDetail={selectedDetail}
            onSelect={selectComplaint}
            onUpdated={(detail) => {
              setSelectedDetail(detail);
              refreshAll();
            }}
          />
        )}

        {tab === "officer" && (
          <OfficerDashboardView
            summary={summary}
            complaints={complaints}
            slaRules={slaRules}
            onInspect={async (id) => {
              await selectComplaint(id);
              setTab("tracker");
            }}
          />
        )}

        {tab === "tracker" && (
          <TicketTrackerView
            detail={selectedDetail}
            onLoaded={(detail) => setSelectedDetail(detail)}
          />
        )}
      </main>
    </div>
  );
}
