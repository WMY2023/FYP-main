# Clarity Clinic

A Streamlit prototype for doctor-controlled, patient-friendly medical report explanations.

## Included requirements

- Patient medical reports are stored in SQLite.
- Reports can be uploaded as TXT, Markdown, or text-based PDF files.
- Draft generation uses the selected report plus the most relevant saved medical-reference passages retrieved with BM25. References may support general explanations; the report remains authoritative for patient-specific findings, and conflicts should be flagged for clinician review. Retrieved passages are saved with the draft for review. The doctor-review controls contain (1) Content Tone (Paternalistic, Informative, Interpretive, or Deliberative), (2) Reading Time (Urgency: 3 mins or Non-urgency: 5 mins), and (3) Information Type (Primary and below, Secondary, or Post-secondary and above). AI may suggest values, but the doctor reviews and can change every control before generating the draft.
- Doctors can review heuristic risk/context flags, edit drafts, tag edits, and approve them before release.
- Doctors can permanently delete unapproved drafts or patient reports after confirmation. Removing a patient report also removes its linked drafts, approved explanations, communication records, and audit history.
- Patients see only approved explanations; original drafts, approved text, controls, edit tags, and structured diffs are stored in SQLite.
- Doctors can generate a handoff summary from a patient's saved reports.
- The Knowledge Base is the fourth doctor workspace tab. Its saved medical-reference chunks are retrieved for draft generation; style references are excluded from clinical retrieval.
- OpenAI generation is optional; without an API key the app shows report excerpts for clinician review.

## Run

```powershell
cd C:\Users\wmywm\Desktop\FYP
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Copy `.env.example` to `.env` and configure the values for your environment. The app loads `.env` automatically:

```text
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
DATABASE_BACKEND=sqlite
DATABASE_PATH=data/medical_assistant.db
```

### Use Azure SQL Database

1. Install **Microsoft ODBC Driver 18 for SQL Server** on the machine running the app.
2. Install Python dependencies with `pip install -r requirements.txt`.
3. In `.env`, set `DATABASE_BACKEND=azure_sql` and provide `AZURE_SQL_CONNECTION_STRING` (template in `.env.example`), or set `AZURE_SQL_SERVER`, `AZURE_SQL_DATABASE`, `AZURE_SQL_USERNAME`, and `AZURE_SQL_PASSWORD` separately. Keep the real password only in your ignored local `.env` or your deployment's secret store.
4. In the Azure SQL server networking settings, allow connections from the machine running Streamlit.
5. Start the app. It creates the required application tables and indexes on startup.

Switching to Azure does not copy existing SQLite data. Migrate any reports you need before using Azure as the active database. To return to local SQLite, set `DATABASE_BACKEND=sqlite`.

Use fictional or de-identified data. The Doctor/Patient selector is a demo switch, not authentication; patient IDs do not provide access control. Risk flags are keyword heuristics and do not detect every abnormal result. This prototype is not a diagnostic tool. Production use requires real authentication and authorization, privacy/security controls, clinical validation, and operational review.
