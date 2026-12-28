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
    "Primary and below": "plain language suitable for primary-level readers",
    "Secondary": "moderate detail with subject terms explained briefly",
    "Post-secondary and above": "more detailed subject language while remaining understandable",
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
    "Urgency (3 mins)": 390,
    "Non-urgency (5 mins)": 650,
}
EDIT_TAG_OPTIONS = [
    "Tone or assertiveness adjusted",
    "Information type or detail adjusted",
    "Uncertainty clarified",
    "Unsupported wording removed",
    "Clinical wording corrected",
    "Other",
]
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
            "its stated conclusions. State missing context when relevant.\n\n"
            "Apply these three doctor-selected controls exactly:\n"
            f"1. Content tone: {controls['tone']} — {TONE_OPTIONS[controls['tone']]}\n"
            f"2. Reading time: {controls['reading_time']} — "
            f"keep the final article within {word_limit} words.\n"
            f"3. Information type: {controls['readability']} — "
            f"{COMPLEXITY_OPTIONS[controls['readability']]}\n"
            "Make the content tone, length, vocabulary, and explanation detail consistent "
            "with all three choices. Do not change or ignore them.\n\n"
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
    reading_time = "Urgency (3 mins)"
    with st.form("draft_controls_form"):
        selected_report_id = st.selectbox(
            "Report", list(report_map),
            format_func=lambda key: report_map[key]["title"],
        )
        recommendation_key = f"control_recommendation::{selected_report_id}"

        recommendation = st.session_state.get(recommendation_key)
        with st.expander("Control-to-Article Mapping", expanded=True):
            st.markdown(
                "**1. Content Tone** — choose how the article speaks.\n\n"
                "**2. Reading Time** — control the article length.\n\n"
                "**3. Information Type** — control language and detail for the reader."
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
                "readability": "Primary and below",
                "reading_time": "Urgency (3 mins)",
            }

        tone_column, reading_time_column, information_column = st.columns(3)
        with tone_column:
            tone = st.selectbox(
                "1. Content tone",
                list(TONE_OPTIONS),
                index=list(TONE_OPTIONS).index(suggested["tone"]),
            )
        with reading_time_column:
            reading_time = st.selectbox(
                "2. Reading time",
                list(READING_TIME_OPTIONS),
                index=list(READING_TIME_OPTIONS).index(suggested["reading_time"]),
            )
        with information_column:
            readability = st.selectbox(
                "3. Information type",
                list(COMPLEXITY_OPTIONS),
                index=list(COMPLEXITY_OPTIONS).index(suggested["readability"]),
            )
        st.caption("AI selects a preview; the doctor must review and may change every control before approval.")
        generate = st.form_submit_button("Generate report-only draft", type="primary")
    if generate:
        controls = {
            "tone": tone,
            "readability": readability,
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
    st.caption(f"Draft model: {draft['model']} · Generated from report only.")
    with st.expander("Source report", expanded=False):
        st.text(report_map[draft["report_id"]]["report_text"])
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
    """Suggest the three visible doctor-review controls."""
    report_lower = report.lower()
    fallback = {
        "tone": "Informative",
        "readability": "Primary and below",
        "reading_time": "Urgency (3 mins)",
    }

    if any(word in report_lower for word in ("technical", "advanced", "detailed")):
        fallback["readability"] = "Post-secondary and above"

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return fallback, "heuristic-preview", "Local preview based on the report."

    try:
        from openai import OpenAI

        prompt = (
            "Select suitable doctor-preview control values for this report. "
            "Reading-time choices are presentation controls, not clinical triage. "
            "Return only valid JSON.\n\n"
            "Allowed values:\n"
            f"tone: {list(TONE_OPTIONS)}\n"
            f"readability: {list(COMPLEXITY_OPTIONS)}\n"
            f"reading_time: {list(READING_TIME_OPTIONS)}\n\n"
            "Return JSON with exactly these keys: tone, readability, "
            "reading_time, rationale.\n\n"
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
            "readability": set(COMPLEXITY_OPTIONS),
            "reading_time": set(READING_TIME_OPTIONS),
        }
        if any(key not in allowed or suggested.get(key) not in allowed[key] for key in allowed):
            raise ValueError("AI returned an unsupported control value")
        return suggested, os.getenv("OPENAI_MODEL", "gpt-6.1-terra"), rationale
    except Exception as error:
        st.warning(f"AI control preview unavailable; using the safe local preview: {error}")
        return fallback, "heuristic-preview", "Local preview based on the report."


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
        st.subheader("Medical references")
        st.caption(
            "Stored references are not used to generate report explanations; drafts "
            "are generated from the selected report alone."
        )
        with st.form("reference_form", clear_on_submit=True):
            reference_title = st.text_input("Reference title")
            reference_file = st.file_uploader(
                "Upload a file", type=["txt", "md", "pdf"]
            )
            add_reference = st.form_submit_button("Save reference")
        if add_reference:
            if not reference_title or not reference_file:
                st.error("Reference title and file are required.")
            else:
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
                    reference_title, "", "", reference_text,
                    reference_type="medical",
                )
                st.cache_data.clear()
                st.success(f"Saved reference ({count} sections).")
        references = list_references()
        st.metric("Saved references", len({
            (reference["document_title"], reference["publisher"], reference["source"])
            for reference in references
        }))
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
                    f"{key[1]} · {reference_groups[key]} sections"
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
