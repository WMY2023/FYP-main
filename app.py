import os
import json
from io import BytesIO
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pypdf import PdfReader
import streamlit as st

load_dotenv(Path(__file__).with_name(".env"))

from clinical_workflow import extract_review_flags
from database import (
    approve_explanation_draft,
    delete_reference,
    list_approved_explanations,
    list_approved_draft_audits,
    list_communications,
    list_explanation_drafts,
    list_references,
    list_reports,
    save_patient_report,
    save_reference,
    save_explanation_draft,
)


st.set_page_config(page_title="Clarity Clinic", page_icon="+", layout="wide")

TONE_OPTIONS = {
    "Paternalistic": (
        "doctor-directed, authoritative, and focused on clear recommendations "
        "while remaining respectful and transparent about uncertainty"
    ),
    "Informative": (
        "neutral, factual, and balanced, focusing on clearly explaining the "
        "report without recommending a particular choice"
    ),
    "Interpretive": (
        "focused on translating medical findings into understandable meaning "
        "and explaining what they may mean in context without diagnosing"
    ),
    "Deliberative": (
        "shared-decision oriented, presenting reasonable options, trade-offs, "
        "uncertainties, and questions for discussion with the doctor"
    ),
}
COMPLEXITY_OPTIONS = {
    "一般民眾": "plain language suitable for a general adult reader",
    "高中程度": "moderate detail with medical terms explained briefly",
    "進階閱讀": "more detailed clinical language while remaining understandable",
}
ASSERTIVENESS_OPTIONS = {
    "Gentle": "warm and supportive; avoid commands",
    "Balanced": "clear and respectful; explain options without being forceful",
    "Direct": "concise and explicit while remaining respectful",
}
CERTAINTY_OPTIONS = {
    "Cautious": "use clear hedging and distinguish reported findings from interpretation",
    "Match the report": "preserve the report's stated degree of certainty; do not strengthen it",
    "Explain uncertainty": "explicitly name what is uncertain and what information is missing",
}
URGENCY_OPTIONS = [
    "Not specified — do not infer urgency",
    "Routine follow-up (doctor selected)",
    "Prompt follow-up (doctor selected)",
    "Urgent follow-up (doctor selected)",
]
READING_TIME_OPTIONS = {
    "About 1 minute (~130 words)": 130,
    "About 3 minutes (~390 words)": 390,
    "About 5 minutes (~650 words)": 650,
}
EDIT_TAG_OPTIONS = [
    "Tone or assertiveness adjusted",
    "Readability or detail adjusted",
    "Uncertainty clarified",
    "Unsupported wording removed",
    "Clinical wording corrected",
    "Other",
]
REFERENCE_TYPES = {
    "Medical reference": "medical",
    "Tone / communication reference": "tone",
}


def extract_report_text(file_name: str, file_bytes: bytes) -> str:
    if file_name.lower().endswith(".pdf"):
        reader = PdfReader(BytesIO(file_bytes))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
    return file_bytes.decode("utf-8").strip()


def make_fallback_draft(report: str, reading_time: str) -> str:
    excerpt = report.strip()[:900]
    return (
        "Report-only draft (local demo):\n\n"
        f"Report excerpt:\n{excerpt}\n\n"
        f"Reading-time target: {reading_time}. "
        "This is a draft for clinician review, not a diagnosis or a treatment plan."
    )


def generate_report_draft(report: str, controls: dict[str, str]) -> tuple[str, str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return make_fallback_draft(report, controls["reading_time"]), "local-grounded-demo"

    try:
        from openai import OpenAI

        word_limit = READING_TIME_OPTIONS[controls["reading_time"]]
        prompt = (
            "You are drafting a patient-friendly explanation of a medical report for "
            "clinician review. Use only facts explicitly present in REPORT; do not use "
            "outside knowledge, diagnose, infer missing facts, or recommend treatment. "
            "Preserve the report's diagnostic certainty and quote or clearly attribute "
            "its stated conclusions. The selected urgency is supplied by the clinician; "
            "do not independently triage or upgrade it. State missing context when "
            "relevant. Keep within the requested word limit.\n\n"
            f"Tone: {controls['tone']} — {TONE_OPTIONS[controls['tone']]}\n"
            f"Assertiveness: {controls['assertiveness']} — "
            f"{ASSERTIVENESS_OPTIONS[controls['assertiveness']]}\n"
            f"Certainty: {controls['certainty']} — "
            f"{CERTAINTY_OPTIONS[controls['certainty']]}\n"
            f"Readability: {controls['readability']} — "
            f"{COMPLEXITY_OPTIONS[controls['readability']]}\n"
            f"Clinician-selected urgency: {controls['urgency']}\n"
            f"Reading time: {controls['reading_time']} (maximum {word_limit} words)\n\n"
            f"REPORT (the only clinical source):\n{report}"
        )
        client = OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL"))
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-6.1-terra"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return (
            response.choices[0].message.content or "No draft was returned.",
            os.getenv("OPENAI_MODEL", "gpt-6.1-terra"),
        )
    except Exception as error:
        st.warning(f"LLM unavailable, using report excerpt for clinician review: {error}")
        return make_fallback_draft(report, controls["reading_time"]), "local-grounded-demo"


def generate_patient_profile(reports: list[dict[str, Any]]) -> tuple[str, str]:
    source = "\n\n".join(
        f"REPORT: {report['title']} ({report['created_at']})\n"
        f"{report['report_text']}"
        for report in reports
    )
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return generate_patient_profile_without_model(reports), "local-report-excerpts"
    try:
        from openai import OpenAI

        prompt = (
            "Create a concise handoff summary for the next doctor using only the "
            "provided patient reports. Do not diagnose, infer current status, or add "
            "facts not in the reports. Separate dated findings by source report and "
            "state when information is absent or unclear. Preserve uncertainty. "
            "This is a draft for clinician review.\n\n"
            f"PATIENT REPORTS (the only source):\n{source}"
        )
        response = OpenAI(
            api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL")
        ).chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-6.1-terra"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return (
            response.choices[0].message.content or "No profile summary was returned.",
            os.getenv("OPENAI_MODEL", "gpt-6.1-terra"),
        )
    except Exception as error:
        st.warning(f"LLM unavailable, showing source report excerpts: {error}")
        return generate_patient_profile_without_model(reports), "local-report-excerpts"


def generate_patient_profile_without_model(reports: list[dict[str, Any]]) -> str:
    return "\n\n---\n\n".join(
        f"**{report['title']} · {report['created_at'][:10]}**\n\n"
        f"{report['report_text'].strip()[:700]}"
        for report in reports
    )


def render_patient_explanations(patient_id: str) -> None:
    st.subheader("Doctor-approved explanations")
    explanations = list_approved_explanations(patient_id)
    if not explanations:
        st.info("There are no doctor-approved explanations available for this patient.")
        return
    for item in explanations:
        label = f"{item['report_title']} · approved {item['approved_at'][:16].replace('T', ' ')}"
        with st.expander(label):
            st.markdown(item["approved_text"])


def render_doctor_review(patient_id: str, doctor_id: str) -> None:
    st.subheader("Generate, review, and approve")
    if st.session_state.pop("approval_notice", False):
        st.success("Approved. The patient can now view this version.")
    if not patient_id:
        st.info("Enter a Patient ID in the sidebar to manage report drafts.")
        return
    reports = list_reports(patient_id)
    if not reports:
        st.info("Save a report for this patient before generating a draft.")
        return
    report_map = {report["id"]: report for report in reports}
    assertiveness = "Balanced"
    certainty = "Match the report"
    urgency = URGENCY_OPTIONS[0]
    reading_time = "About 3 minutes (~390 words)"
    with st.form("draft_controls_form"):
        selected_report_id = st.selectbox(
            "Report", list(report_map),
            format_func=lambda key: report_map[key]["title"],
        )
        recommendation_key = f"control_recommendation::{selected_report_id}"

        recommendation = st.session_state.get(recommendation_key)
        with st.expander("Control-to-Article Mapping", expanded=True):
            st.markdown(
                "**1. Tone & Assertiveness** — choose how the article speaks and how firmly it presents options.\n\n"
                "**2. Diagnostic Certainty / Hedging** — preserve or clarify the report's stated certainty.\n\n"
                "**3. Readability & Jargon Tier** — control language and detail for the reader.\n\n"
                "**4. Urgency & Reading-Time Budget** — urgency remains doctor-selected; reading time controls article length."
            )
        preview = st.form_submit_button("Preview AI-suggested controls", type="secondary")
        if preview:
            suggested, model, rationale = recommend_generation_controls(
                report_map[selected_report_id]["report_text"]
            )
            st.session_state[recommendation_key] = {
                "values": suggested,
                "model": model,
                "rationale": rationale,
            }
            st.rerun()

        if recommendation:
            st.success(
                f"AI preview · {recommendation['model']} — "
                f"{recommendation['rationale']}"
            )
            suggested = recommendation["values"]
        else:
            suggested = {
                "tone": "Informative",
                "assertiveness": "Balanced",
                "certainty": "Match the report",
                "readability": "一般民眾",
                "urgency": URGENCY_OPTIONS[0],
                "reading_time": "About 3 minutes (~390 words)",
            }

        tone_column, assertiveness_column = st.columns(2)
        with tone_column:
            tone = st.selectbox(
                "1. Tone",
                list(TONE_OPTIONS),
                index=list(TONE_OPTIONS).index(suggested["tone"]),
            )
        with assertiveness_column:
            assertiveness = st.selectbox(
                "1. Assertiveness",
                list(ASSERTIVENESS_OPTIONS),
                index=list(ASSERTIVENESS_OPTIONS).index(suggested["assertiveness"]),
            )

        certainty_column, readability_column = st.columns(2)
        with certainty_column:
            certainty = st.selectbox(
                "2. Diagnostic certainty / hedging",
                list(CERTAINTY_OPTIONS),
                index=list(CERTAINTY_OPTIONS).index(suggested["certainty"]),
            )
        with readability_column:
            readability = st.selectbox(
                "3. Readability & jargon tier",
                list(COMPLEXITY_OPTIONS),
                index=list(COMPLEXITY_OPTIONS).index(suggested["readability"]),
            )

        urgency_column, reading_time_column = st.columns(2)
        with urgency_column:
            urgency = st.selectbox(
                "4. Urgency (doctor selected)",
                URGENCY_OPTIONS,
                index=URGENCY_OPTIONS.index(suggested["urgency"]),
                help="The AI preview must not infer urgency.",
            )
        with reading_time_column:
            reading_time = st.selectbox(
                "4. Reading-time budget",
                list(READING_TIME_OPTIONS),
                index=list(READING_TIME_OPTIONS).index(suggested["reading_time"]),
            )
        st.caption("AI selects a preview; the doctor must review and may change every control before approval.")
        generate = st.form_submit_button("Generate report-only draft", type="primary")
    if generate:
        controls = {
            "tone": tone,
            "assertiveness": assertiveness,
            "certainty": certainty,
            "readability": readability,
            "urgency": urgency,
            "reading_time": reading_time,
        }
        selected_report = report_map[selected_report_id]
        draft_text, model = generate_report_draft(selected_report["report_text"], controls)
        flags = extract_review_flags(selected_report["report_text"])
        draft_id = save_explanation_draft(
            patient_id, selected_report_id, controls, draft_text, flags, model
        )
        st.session_state["selected_draft_id"] = draft_id
        st.rerun()

    drafts = list_explanation_drafts(patient_id)
    if not drafts:
        st.info("No drafts are awaiting review.")
        return
    draft_ids = [draft["id"] for draft in drafts]
    saved_selection = st.session_state.get("selected_draft_id")
    selected_index = draft_ids.index(saved_selection) if saved_selection in draft_ids else 0
    selected_draft_id = st.selectbox(
        "Draft awaiting review",
        draft_ids,
        index=selected_index,
        format_func=lambda key: next(
            f"{draft['report_title']} · {draft['created_at'][:16].replace('T', ' ')}"
            for draft in drafts if draft["id"] == key
        ),
    )
    draft = next(item for item in drafts if item["id"] == selected_draft_id)
    flags = json.loads(draft["review_flags_json"])
    st.caption(f"Draft model: {draft['model']} · Generated from report only.")
    with st.expander("Source report", expanded=False):
        st.text(report_map[draft["report_id"]]["report_text"])
    st.markdown("**Review flags — heuristic text checks, not clinical decision support**")
    for flag in flags:
        st.warning(flag)
    with st.form(f"approve_draft_{draft['id']}"):
        edited_text = st.text_area(
            "Edit the draft before release",
            value=draft["raw_draft"],
            height=300,
        )
        edit_tags = st.multiselect("Edit tags", EDIT_TAG_OPTIONS)
        approve = st.form_submit_button("Approve and release to patient", type="primary")
    if approve:
        if not doctor_id:
            st.error("Enter a Doctor ID in the sidebar to record the approver.")
        elif edited_text.strip() != draft["raw_draft"].strip() and not edit_tags:
            st.error("Select at least one edit tag when changing the draft.")
        else:
            approve_explanation_draft(
                draft["id"], edited_text, edit_tags, doctor_id
            )
            st.session_state.pop("selected_draft_id", None)
            st.session_state["approval_notice"] = True
            st.rerun()


def render_patient_profile(patient_id: str) -> None:
    st.subheader("Patient handoff summary")
    if not patient_id:
        st.info("Enter a Patient ID in the sidebar to summarize available reports.")
        return
    reports = list_reports(patient_id)
    if not reports:
        st.info("No report data is available for this patient.")
        return
    st.caption("Generated from this patient's saved reports only. Review before clinical use.")
    source_signature = json.dumps(
        [(report["id"], report["created_at"]) for report in reports]
    )
    if st.button("Summarize for the next doctor", type="primary"):
        summary, model = generate_patient_profile(reports)
        st.session_state["patient_profile_summary"] = summary
        st.session_state["patient_profile_patient_id"] = patient_id
        st.session_state["patient_profile_model"] = model
        st.session_state["patient_profile_source_signature"] = source_signature
    if (
        st.session_state.get("patient_profile_patient_id") == patient_id
        and st.session_state.get("patient_profile_source_signature") == source_signature
    ):
        st.caption(f"Source: {len(reports)} report(s) · {st.session_state['patient_profile_model']}")
        st.markdown(st.session_state["patient_profile_summary"])


def recommend_generation_controls(report: str) -> tuple[dict[str, str], str, str]:
    """Suggest the four doctor-review control groups; urgency is never inferred."""
    report_lower = report.lower()
    fallback = {
        "tone": "Informative",
        "assertiveness": "Balanced",
        "certainty": "Match the report",
        "readability": "一般民眾",
        "urgency": "Not specified — do not infer urgency",
        "reading_time": "About 3 minutes (~390 words)",
    }

    if any(word in report_lower for word in ("uncertain", "unclear", "possible", "may ", "likely")):
        fallback["certainty"] = "Explain uncertainty"
    if any(word in report_lower for word in ("technical", "advanced", "detailed")):
        fallback["readability"] = "進階閱讀"

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return fallback, "heuristic-preview", "Local preview: preserve the report's certainty and do not infer urgency."

    try:
        from openai import OpenAI

        prompt = (
            "Select suitable doctor-preview control values for this report. "
            "The urgency and reading-time choices are presentation controls, not clinical triage. "
            "Never infer urgency from the report. Return only valid JSON.\n\n"
            "Allowed values:\n"
            f"tone: {list(TONE_OPTIONS)}\n"
            f"assertiveness: {list(ASSERTIVENESS_OPTIONS)}\n"
            f"certainty: {list(CERTAINTY_OPTIONS)}\n"
            f"readability: {list(COMPLEXITY_OPTIONS)}\n"
            f"urgency: {URGENCY_OPTIONS}\n"
            f"reading_time: {list(READING_TIME_OPTIONS)}\n\n"
            "Return JSON with exactly these keys: tone, assertiveness, certainty, "
            "readability, urgency, reading_time, rationale.\n\n"
            f"REPORT:\n{report}"
        )
        response = OpenAI(
            api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL")
        ).chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-6.1-terra"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content or "{}"
        suggested = json.loads(raw)
        rationale = str(suggested.pop("rationale", "AI control preview based on the report.")).strip()

        allowed = {
            "tone": set(TONE_OPTIONS),
            "assertiveness": set(ASSERTIVENESS_OPTIONS),
            "certainty": set(CERTAINTY_OPTIONS),
            "readability": set(COMPLEXITY_OPTIONS),
            "urgency": set(URGENCY_OPTIONS),
            "reading_time": set(READING_TIME_OPTIONS),
        }
        if any(key not in allowed or suggested.get(key) not in allowed[key] for key in allowed):
            raise ValueError("AI returned an unsupported control value")
        suggested["urgency"] = "Not specified — do not infer urgency"
        return suggested, os.getenv("OPENAI_MODEL", "gpt-6.1-terra"), rationale
    except Exception as error:
        st.warning(f"AI control preview unavailable; using the safe local preview: {error}")
        return fallback, "heuristic-preview", "Local preview: preserve the report's certainty and do not infer urgency."


st.markdown("# Clarity Clinic")
st.caption("Clinician-reviewed medical report explanations and patient handoffs")
st.warning(
    "Demo only: the Doctor/Patient selector is not authentication. Use fictional or "
    "de-identified data. This tool does not replace clinical judgment."
)

with st.sidebar:
    st.subheader("Workspace")
    role = st.selectbox("Demo role (not secure sign-in)", ["Doctor", "Patient"])
    patient_id = st.text_input("Patient ID", placeholder="e.g. PT-001").strip()
    if role == "Doctor":
        doctor_id = st.text_input("Doctor ID (approval record)", placeholder="e.g. DR-001").strip()
    st.divider()
    st.caption("Storage: SQLite · Drafts are hidden from patients until approved")

if role == "Patient":
    st.header("My approved report explanations")
    if not patient_id:
        st.info("Enter your Patient ID in the sidebar to view approved explanations.")
    else:
        render_patient_explanations(patient_id)
else:
    intake_tab, review_tab, profile_tab, knowledge_tab, records_tab = st.tabs([
        "1 · Report intake", "2 · Draft, review & approve", "3 · Patient profile",
        "4 · Knowledge base", "5 · Records"
    ])

    with intake_tab:
        st.subheader("Patient medical report")
        with st.form("report_form", clear_on_submit=True):
            title = st.text_input("Report title", placeholder="Blood test · 2026-10-31")
            file = st.file_uploader(
                "Upload report file (TXT, Markdown, or PDF)", type=["txt", "md", "pdf"]
            )
            save_report = st.form_submit_button("Save report", type="primary")
        if save_report:
            if not patient_id or not title or not file:
                st.error("Patient ID, report title, and a report file are required.")
            else:
                try:
                    report_text = extract_report_text(file.name, file.getvalue())
                except Exception as error:
                    st.error(f"Could not read the uploaded file: {error}")
                    st.stop()
                if not report_text:
                    st.error("The uploaded file did not contain readable text.")
                    st.stop()
                report_id = save_patient_report(patient_id, title, report_text, file.name)
                st.success(f"Saved report {report_id[:8]} for {patient_id}.")

    with review_tab:
        render_doctor_review(patient_id, doctor_id)

    with profile_tab:
        render_patient_profile(patient_id)

    with knowledge_tab:
        st.subheader("Medical reference knowledge base")
        st.caption(
            "Stored references are not used to generate report explanations; drafts "
            "are generated from the selected report alone."
        )
        with st.form("reference_form", clear_on_submit=True):
            reference_type_label = st.selectbox("Reference type", list(REFERENCE_TYPES))
            reference_tone = (
                st.selectbox("Tone style for this reference", list(TONE_OPTIONS))
                if REFERENCE_TYPES[reference_type_label] == "tone"
                else None
            )
            reference_title = st.text_input("Document title")
            publisher = st.text_input("Publisher / organization")
            source = st.text_input("Source URL or section")
            reference_file = st.file_uploader(
                "Optional reference file", type=["txt", "md", "pdf"]
            )
            reference_text = st.text_area("Reference content", height=260)
            add_reference = st.form_submit_button("Chunk and save reference")
        if add_reference:
            if not reference_title or not (reference_text.strip() or reference_file):
                st.error("Document title and reference content are required.")
            else:
                if reference_file and not reference_text.strip():
                    try:
                        reference_text = extract_report_text(
                            reference_file.name, reference_file.getvalue()
                        )
                    except Exception as error:
                        st.error(f"Could not read the uploaded file: {error}")
                        st.stop()
                    if not reference_text:
                        st.error("The uploaded file did not contain readable text.")
                        st.stop()
                count = save_reference(
                    reference_title, publisher, source, reference_text,
                    reference_type=REFERENCE_TYPES[reference_type_label],
                    tone=reference_tone,
                )
                st.cache_data.clear()
                st.success(f"Saved {count} retrieval chunks.")
        references = list_references()
        st.metric("Indexed chunks", len(references))
        reference_groups: dict[tuple[str, str, str, str], int] = {}
        for reference in references:
            key = (
                reference["reference_type"],
                reference["document_title"],
                reference["publisher"] or "",
                reference["source"] or "",
            )
            reference_groups[key] = reference_groups.get(key, 0) + 1
        if reference_groups:
            selected_reference = st.selectbox(
                "Reference to remove",
                list(reference_groups),
                format_func=lambda key: (
                    f"{key[1]} · {REFERENCE_TYPES.get(key[0], key[0])} · "
                    f"{key[2] or 'publisher not provided'} · {reference_groups[key]} chunks"
                ),
            )
            if st.button("Remove selected reference", type="secondary"):
                reference_type, title, publisher, source = selected_reference
                deleted = delete_reference(title, publisher, source, reference_type)
                st.cache_data.clear()
                st.success(f"Removed {title} ({deleted} chunks).")

    with records_tab:
        st.subheader("Doctor-patient communication records")
        if not patient_id:
            st.info("Enter a Patient ID in the sidebar to view records.")
        else:
            records = list_communications(patient_id)
            if not records:
                st.info("No communication records for this patient yet.")
            for record in records:
                label = f"{record['sender_role']} · {record['created_at'][:16].replace('T', ' ')}"
                with st.expander(label):
                    st.write(record["message_text"])
                    if record["tone"]:
                        st.caption(f"Tone: {record['tone']} · Complexity: {record['complexity']}")
            st.subheader("Draft approval and edit audit")
            for audit in list_approved_draft_audits(patient_id):
                label = (
                    f"{audit['report_title']} · approved "
                    f"{audit['approved_at'][:16].replace('T', ' ')}"
                )
                with st.expander(label):
                    st.caption(f"Approver ID: {audit['doctor_id'] or 'not recorded'}")
                    st.markdown("**Raw AI draft**")
                    st.text(audit["raw_draft"])
                    st.markdown("**Approved version**")
                    st.text(audit["approved_text"])
                    st.markdown("**Edit tags**")
                    st.write(json.loads(audit["edit_tags_json"]))
                    st.markdown("**Structured before/after diff**")
                    st.json(json.loads(audit["diff_json"]))
