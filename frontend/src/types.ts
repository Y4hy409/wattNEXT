export type LanguageHint = "odia" | "english" | "mixed" | "romanized_odia" | "unknown";
export type IntakeMode = "web_form" | "helpline_live" | "voice_upload" | "ivr_transfer" | "structured_import";

export interface Jurisdiction {
  discom?: string | null;
  circle?: string | null;
  division?: string | null;
  subdivision?: string | null;
  section?: string | null;
}

export interface JurisdictionRow {
  jurisdiction_id: number;
  discom: string;
  circle_name: string;
  division_name: string;
  sub_division_name: string;
  section_name: string;
  segment_rural_urban: string;
  reference_version: string;
}

export interface SlaRuleRow {
  rule_id: string;
  complaint_type: string;
  complaint_sub_type: string | null;
  segment_rural_urban: string | null;
  description_of_complaint: string;
  specified_period: string | null;
  sla_hours: number | null;
  rule_reference: string;
}

export interface ComplaintIntakePayload {
  source_channel: string;
  intake_mode: IntakeMode;
  attending_agent_id?: string | null;
  capturing_user_id?: string | null;
  consumer_category: string;
  segment_rural_urban: "RURAL" | "URBAN";
  raw_narrative?: string | null;
  corrected_narrative?: string | null;
  language_hint: LanguageHint;
  reported_location_text?: string | null;
  reported_circle?: string | null;
  reported_division?: string | null;
  reported_sub_division?: string | null;
  reported_section?: string | null;
  stt_used?: boolean;
  stt_model_version?: string | null;
  stt_confidence?: number | null;
}

export interface ComplaintRecord {
  complaint_id: string;
  received_at: string;
  source_channel: string;
  intake_mode: string;
  attending_agent_id: string | null;
  capturing_user_id: string | null;
  consumer_category: string;
  segment_rural_urban: string;
  raw_narrative: string | null;
  corrected_narrative: string | null;
  language_hint: string;
  reported_location_text: string | null;
  reported_circle: string | null;
  reported_division: string | null;
  reported_sub_division: string | null;
  reported_section: string | null;
  stt_used: boolean;
  safety_flag: boolean;
  safety_reason: string | null;
  current_status: string;
  assigned_office: string | null;
  assigned_officer_id: string | null;
  final_complaint_type: string | null;
  final_complaint_sub_type: string | null;
  final_jurisdiction_json: Jurisdiction;
  sla_deadline: string | null;
  created_at: string;
  predicted_category?: string | null;
  classification_confidence?: number | null;
  sla_breach_risk?: string | null;
  sla_rule_reference?: string | null;
}

export interface ComplaintPrediction {
  prediction_id: number;
  predicted_category: string | null;
  predicted_sub_category: string | null;
  classification_confidence: number | null;
  classification_needs_review: boolean;
  classification_model_version: string;
  extracted_location: string | null;
  matched_place_name: string | null;
  predicted_jurisdiction: Jurisdiction;
  location_match_score: number | null;
  location_needs_review: boolean;
  location_reference_version: string;
  estimated_resolution_hours: number | null;
  sla_deadline: string | null;
  sla_breach_risk: string;
  risk_probability: number | null;
  sla_confidence: string;
  sla_rule_reference: string | null;
  sla_needs_review: boolean;
  sla_model_version: string;
}

export interface AuditEntry {
  audit_id: number;
  complaint_id: string;
  actor_id: string;
  actor_role: string;
  action_type: string;
  previous_value: Record<string, unknown> | null;
  new_value: Record<string, unknown>;
  reason: string | null;
  created_at: string;
}

export interface ComplaintDetail {
  complaint: ComplaintRecord;
  latest_prediction: ComplaintPrediction | null;
  predictions: ComplaintPrediction[];
  audit_log: AuditEntry[];
}

export interface DashboardSummary {
  total_complaints: number;
  urgent_safety_alerts: number;
  high_sla_risk_open: number;
  by_status: { label: string; count: number }[];
  by_channel: { label: string; count: number }[];
  modules_plugged_in: Record<string, boolean>;
}

export interface SttResponse {
  raw_transcript: string;
  language_detected: LanguageHint;
  confidence: number;
  model_candidate: string;
  needs_operator_correction: boolean;
  error: string | null;
  is_stub: boolean;
}
