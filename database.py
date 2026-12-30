import os
import json
import difflib
import sqlite3
import uuid
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Sequence


DEFAULT_DATABASE_PATH = "data/medical_assistant.db"


class _SqlServerResult:
    def __init__(self, cursor: Any) -> None:
        self._cursor = cursor

    @property
    def rowcount(self) -> int:
        return self._cursor.rowcount

    def fetchone(self) -> dict[str, Any] | None:
        row = self._cursor.fetchone()
        if row is None:
            return None
        return {
            column[0]: value
            for column, value in zip(self._cursor.description, row)
        }

    def __iter__(self):
        columns = [column[0] for column in self._cursor.description]
        for row in self._cursor:
            yield dict(zip(columns, row))


class _SqlServerConnection:
    def __init__(self, connection: Any) -> None:
        self._connection = connection

    def execute(self, query: str, parameters: Sequence[Any] = ()) -> _SqlServerResult:
        cursor = self._connection.cursor()
        if parameters:
            cursor.execute(query, parameters)
        else:
            cursor.execute(query)
        return _SqlServerResult(cursor)

    def executemany(self, query: str, parameters: list[tuple[Any, ...]]) -> _SqlServerResult:
        cursor = self._connection.cursor()
        cursor.executemany(query, parameters)
        return _SqlServerResult(cursor)


@contextmanager
def _get_sql_server_connection():
    connection_string = os.getenv("AZURE_SQL_CONNECTION_STRING", "").strip()
    if not connection_string:
        server = os.getenv("AZURE_SQL_SERVER") or os.getenv("Server")
        database = (
            os.getenv("AZURE_SQL_DATABASE")
            or os.getenv("Database")
            or os.getenv("Initial Catalog")
        )
        username = (
            os.getenv("AZURE_SQL_USERNAME")
            or os.getenv("User ID")
            or os.getenv("Uid")
        )
        password = os.getenv("AZURE_SQL_PASSWORD") or os.getenv("Password") or os.getenv("Pwd")
        if not server or not database or not username or not password:
            missing = [
                name for name, value in (
                    ("Server", server),
                    ("Database", database),
                    ("User ID", username),
                    ("Password", password),
                )
                if not value
            ]
            raise RuntimeError(
                "Set AZURE_SQL_CONNECTION_STRING or provide the missing Azure SQL "
                "settings: " + ", ".join(missing)
            )

        driver = os.getenv("AZURE_SQL_DRIVER", "ODBC Driver 18 for SQL Server")

        def quoted(value: str) -> str:
            return "{" + value.replace("}", "}}") + "}"

        connection_string = (
            f"DRIVER={quoted(driver)};SERVER={quoted(server)};"
            f"DATABASE={quoted(database)};UID={quoted(username)};"
            f"PWD={quoted(password)};Encrypt=yes;TrustServerCertificate=no;"
            "Connection Timeout=30;"
        )

    try:
        import pyodbc
    except ImportError as error:
        raise RuntimeError(
            "Azure SQL requires pyodbc and Microsoft ODBC Driver 18 for SQL Server."
        ) from error

    raw_connection = pyodbc.connect(connection_string, timeout=30)
    try:
        yield _SqlServerConnection(raw_connection)
        raw_connection.commit()
    except Exception:
        raw_connection.rollback()
        raise
    finally:
        raw_connection.close()


@contextmanager
def get_connection():
    backend = os.getenv("DATABASE_BACKEND", "sqlite").strip().lower()
    if backend == "azure_sql":
        with _get_sql_server_connection() as connection:
            yield connection
        return
    if backend != "sqlite":
        raise ValueError("DATABASE_BACKEND must be 'sqlite' or 'azure_sql'.")

    database_path = Path(os.getenv("DATABASE_PATH", DEFAULT_DATABASE_PATH))
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=5)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_database() -> None:
    if os.getenv("DATABASE_BACKEND", "sqlite").strip().lower() == "azure_sql":
        with get_connection() as connection:
            _init_sql_server_database(connection)
        return

    with get_connection() as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS patient_reports (
                id TEXT PRIMARY KEY, patient_id TEXT NOT NULL, title TEXT NOT NULL,
                report_text TEXT NOT NULL, file_name TEXT, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS communication_records (
                id TEXT PRIMARY KEY, patient_id TEXT NOT NULL, report_id TEXT,
                sender_role TEXT NOT NULL, message_text TEXT NOT NULL,
                tone TEXT, complexity TEXT, created_at TEXT NOT NULL,
                FOREIGN KEY(report_id) REFERENCES patient_reports(id)
            );
            CREATE TABLE IF NOT EXISTS reference_chunks (
                id TEXT PRIMARY KEY, document_title TEXT NOT NULL, publisher TEXT,
                source TEXT, reference_type TEXT NOT NULL DEFAULT 'medical',
                tone TEXT,
                chunk_number INTEGER NOT NULL, chunk_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS explanation_drafts (
                id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                report_id TEXT NOT NULL,
                controls_json TEXT NOT NULL,
                raw_draft TEXT NOT NULL,
                reference_context_json TEXT NOT NULL DEFAULT '[]',
                approved_text TEXT,
                diff_json TEXT NOT NULL DEFAULT '[]',
                edit_tags_json TEXT NOT NULL DEFAULT '[]',
                review_flags_json TEXT NOT NULL DEFAULT '[]',
                model TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'draft',
                doctor_id TEXT,
                created_at TEXT NOT NULL,
                approved_at TEXT,
                FOREIGN KEY(report_id) REFERENCES patient_reports(id)
            );
        """)
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(reference_chunks)")
        }
        if "reference_type" not in columns:
            connection.execute(
                "ALTER TABLE reference_chunks ADD COLUMN reference_type TEXT NOT NULL DEFAULT 'medical'"
            )
        if "tone" not in columns:
            connection.execute("ALTER TABLE reference_chunks ADD COLUMN tone TEXT")
        draft_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(explanation_drafts)")
        }
        if "diff_json" not in draft_columns:
            connection.execute(
                "ALTER TABLE explanation_drafts ADD COLUMN diff_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "reference_context_json" not in draft_columns:
            connection.execute(
                "ALTER TABLE explanation_drafts ADD COLUMN "
                "reference_context_json TEXT NOT NULL DEFAULT '[]'"
            )
        connection.executescript("""
            CREATE INDEX IF NOT EXISTS idx_patient_reports_patient_created
                ON patient_reports(patient_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_communication_patient_report_created
                ON communication_records(patient_id, report_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_reference_type_created_chunk
                ON reference_chunks(reference_type, created_at DESC, chunk_number);
            CREATE INDEX IF NOT EXISTS idx_reference_lookup
                ON reference_chunks(reference_type, tone, document_title, publisher, source);
            CREATE INDEX IF NOT EXISTS idx_explanation_drafts_patient_status
                ON explanation_drafts(patient_id, status, created_at DESC);
        """)


def _init_sql_server_database(connection: _SqlServerConnection) -> None:
    table_definitions = [
        """IF OBJECT_ID(N'dbo.patient_reports', N'U') IS NULL
           CREATE TABLE dbo.patient_reports (
               id NVARCHAR(36) NOT NULL PRIMARY KEY,
               patient_id NVARCHAR(255) NOT NULL,
               title NVARCHAR(255) NOT NULL,
               report_text NVARCHAR(MAX) NOT NULL,
               file_name NVARCHAR(255) NULL,
               created_at NVARCHAR(40) NOT NULL
           )""",
        """IF OBJECT_ID(N'dbo.communication_records', N'U') IS NULL
           CREATE TABLE dbo.communication_records (
               id NVARCHAR(36) NOT NULL PRIMARY KEY,
               patient_id NVARCHAR(255) NOT NULL,
               report_id NVARCHAR(36) NULL,
               sender_role NVARCHAR(50) NOT NULL,
               message_text NVARCHAR(MAX) NOT NULL,
               tone NVARCHAR(100) NULL,
               complexity NVARCHAR(100) NULL,
               created_at NVARCHAR(40) NOT NULL,
               FOREIGN KEY (report_id) REFERENCES dbo.patient_reports(id)
           )""",
        """IF OBJECT_ID(N'dbo.reference_chunks', N'U') IS NULL
           CREATE TABLE dbo.reference_chunks (
               id NVARCHAR(36) NOT NULL PRIMARY KEY,
               document_title NVARCHAR(255) NOT NULL,
               publisher NVARCHAR(255) NULL,
               source NVARCHAR(512) NULL,
               reference_type NVARCHAR(20) NOT NULL DEFAULT 'medical',
               tone NVARCHAR(100) NULL,
               chunk_number INT NOT NULL,
               chunk_text NVARCHAR(MAX) NOT NULL,
               created_at NVARCHAR(40) NOT NULL
           )""",
        """IF OBJECT_ID(N'dbo.explanation_drafts', N'U') IS NULL
           CREATE TABLE dbo.explanation_drafts (
               id NVARCHAR(36) NOT NULL PRIMARY KEY,
               patient_id NVARCHAR(255) NOT NULL,
               report_id NVARCHAR(36) NOT NULL,
               controls_json NVARCHAR(MAX) NOT NULL,
               raw_draft NVARCHAR(MAX) NOT NULL,
               reference_context_json NVARCHAR(MAX) NOT NULL DEFAULT '[]',
               approved_text NVARCHAR(MAX) NULL,
               diff_json NVARCHAR(MAX) NOT NULL DEFAULT '[]',
               edit_tags_json NVARCHAR(MAX) NOT NULL DEFAULT '[]',
               review_flags_json NVARCHAR(MAX) NOT NULL DEFAULT '[]',
               model NVARCHAR(255) NOT NULL,
               status NVARCHAR(20) NOT NULL DEFAULT 'draft',
               doctor_id NVARCHAR(255) NULL,
               created_at NVARCHAR(40) NOT NULL,
               approved_at NVARCHAR(40) NULL,
               FOREIGN KEY (report_id) REFERENCES dbo.patient_reports(id)
           )""",
    ]
    for definition in table_definitions:
        connection.execute(definition)

    migrations = [
        """IF COL_LENGTH(N'dbo.reference_chunks', N'reference_type') IS NULL
           ALTER TABLE dbo.reference_chunks
           ADD reference_type NVARCHAR(20) NOT NULL
               CONSTRAINT DF_reference_chunks_reference_type DEFAULT 'medical'""",
        """IF COL_LENGTH(N'dbo.reference_chunks', N'tone') IS NULL
           ALTER TABLE dbo.reference_chunks ADD tone NVARCHAR(100) NULL""",
        """IF COL_LENGTH(N'dbo.explanation_drafts', N'diff_json') IS NULL
           ALTER TABLE dbo.explanation_drafts
           ADD diff_json NVARCHAR(MAX) NOT NULL
               CONSTRAINT DF_explanation_drafts_diff_json DEFAULT '[]'""",
        """IF COL_LENGTH(N'dbo.explanation_drafts', N'reference_context_json') IS NULL
           ALTER TABLE dbo.explanation_drafts
           ADD reference_context_json NVARCHAR(MAX) NOT NULL
               CONSTRAINT DF_explanation_drafts_reference_context_json DEFAULT '[]'""",
    ]
    for migration in migrations:
        connection.execute(migration)

    index_definitions = [
        ("idx_patient_reports_patient_created", "patient_reports", "patient_id, created_at DESC"),
        ("idx_communication_patient_report_created", "communication_records", "patient_id, report_id, created_at"),
        ("idx_reference_type_created_chunk", "reference_chunks", "reference_type, created_at DESC, chunk_number"),
        ("idx_explanation_drafts_patient_status", "explanation_drafts", "patient_id, status, created_at DESC"),
    ]
    for name, table, columns in index_definitions:
        connection.execute(
            f"""IF NOT EXISTS (
                    SELECT 1 FROM sys.indexes
                    WHERE name = N'{name}' AND object_id = OBJECT_ID(N'dbo.{table}')
                )
                CREATE INDEX {name} ON dbo.{table} ({columns})"""
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return str(uuid.uuid4())


def save_patient_report(patient_id: str, title: str, report_text: str,
                        file_name: str | None = None) -> str:
    report_id = _new_id()
    with get_connection() as connection:
        connection.execute(
            "INSERT INTO patient_reports VALUES (?, ?, ?, ?, ?, ?)",
            (report_id, patient_id.strip(), title.strip(), report_text.strip(),
             file_name, _now()),
        )
    return report_id


def delete_patient_report(patient_id: str, report_id: str) -> dict[str, int]:
    patient_id = patient_id.strip()
    with get_connection() as connection:
        report = connection.execute(
            "SELECT patient_id FROM patient_reports WHERE id = ?", (report_id,)
        ).fetchone()
        if report is None:
            raise ValueError("report does not exist")
        if report["patient_id"] != patient_id:
            raise ValueError("report does not belong to the specified patient")

        communications_deleted = connection.execute(
            "DELETE FROM communication_records WHERE report_id = ?", (report_id,)
        ).rowcount
        drafts_deleted = connection.execute(
            "DELETE FROM explanation_drafts WHERE report_id = ?", (report_id,)
        ).rowcount
        report_deleted = connection.execute(
            "DELETE FROM patient_reports WHERE id = ? AND patient_id = ?",
            (report_id, patient_id),
        ).rowcount
        if report_deleted != 1:
            raise ValueError("report could not be deleted")

    return {
        "reports": report_deleted,
        "drafts": drafts_deleted,
        "communications": communications_deleted,
    }


def save_communication(patient_id: str, report_id: str | None, sender_role: str,
                       message_text: str, tone: str | None = None,
                       complexity: str | None = None) -> str:
    message_id = _new_id()
    with get_connection() as connection:
        connection.execute(
            "INSERT INTO communication_records VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (message_id, patient_id.strip(), report_id, sender_role,
             message_text.strip(), tone, complexity, _now()),
        )
    return message_id


def save_explanation_draft(patient_id: str, report_id: str, controls: dict[str, str],
                           raw_draft: str, review_flags: list[str], model: str,
                           reference_context: list[dict[str, Any]] | None = None) -> str:
    draft_id = _new_id()
    with get_connection() as connection:
        report = connection.execute(
            "SELECT patient_id FROM patient_reports WHERE id = ?", (report_id,)
        ).fetchone()
        if report is None or report["patient_id"] != patient_id.strip():
            raise ValueError("report does not belong to the specified patient")
        connection.execute(
            """INSERT INTO explanation_drafts
               (id, patient_id, report_id, controls_json, raw_draft,
                reference_context_json, review_flags_json, model, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (draft_id, patient_id.strip(), report_id, json.dumps(controls, ensure_ascii=False),
             raw_draft, json.dumps(reference_context or [], ensure_ascii=False),
             json.dumps(review_flags, ensure_ascii=False), model, _now()),
        )
    return draft_id


def delete_explanation_draft(patient_id: str, draft_id: str) -> None:
    patient_id = patient_id.strip()
    with get_connection() as connection:
        draft = connection.execute(
            "SELECT patient_id, status FROM explanation_drafts WHERE id = ?",
            (draft_id,),
        ).fetchone()
        if draft is None:
            raise ValueError("draft does not exist")
        if draft["patient_id"] != patient_id:
            raise ValueError("draft does not belong to the specified patient")
        if draft["status"] != "draft":
            raise ValueError("only unapproved drafts can be deleted")

        deleted = connection.execute(
            """DELETE FROM explanation_drafts
               WHERE id = ? AND patient_id = ? AND status = 'draft'""",
            (draft_id, patient_id),
        ).rowcount
        if deleted != 1:
            raise ValueError("draft could not be deleted")


def list_explanation_drafts(patient_id: str, status: str = "draft") -> list[dict[str, Any]]:
    with get_connection() as connection:
        return [
            dict(row)
            for row in connection.execute(
                """SELECT d.*, r.title AS report_title
                   FROM explanation_drafts d
                   JOIN patient_reports r ON r.id = d.report_id
                   WHERE d.patient_id = ? AND d.status = ?
                   ORDER BY d.created_at DESC""",
                (patient_id.strip(), status),
            )
        ]


def approve_explanation_draft(draft_id: str, approved_text: str,
                              edit_tags: list[str], doctor_id: str) -> str:
    approved_text = approved_text.strip()
    if not approved_text:
        raise ValueError("approved_text cannot be empty")
    approved_at = _now()
    with get_connection() as connection:
        draft = connection.execute(
            """SELECT patient_id, report_id, controls_json, raw_draft, status
               FROM explanation_drafts WHERE id = ?""",
            (draft_id,),
        ).fetchone()
        if draft is None:
            raise ValueError("draft does not exist")
        if draft["status"] != "draft":
            raise ValueError("only drafts can be approved")
        controls = json.loads(draft["controls_json"])
        draft_lines = draft["raw_draft"].splitlines()
        approved_lines = approved_text.splitlines()
        diff = [
            {
                "operation": operation,
                "before": draft_lines[i1:i2],
                "after": approved_lines[j1:j2],
            }
            for operation, i1, i2, j1, j2 in difflib.SequenceMatcher(
                a=draft_lines, b=approved_lines, autojunk=False
            ).get_opcodes()
            if operation != "equal"
        ]
        cursor = connection.execute(
            """UPDATE explanation_drafts
               SET approved_text = ?, diff_json = ?, edit_tags_json = ?, status = 'approved',
                   doctor_id = ?, approved_at = ?
               WHERE id = ? AND status = 'draft'""",
            (approved_text, json.dumps(diff, ensure_ascii=False),
             json.dumps(edit_tags, ensure_ascii=False),
             doctor_id.strip(), approved_at, draft_id),
        )
        if cursor.rowcount != 1:
            raise ValueError("draft was already approved")
        connection.execute(
            """INSERT INTO communication_records
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (_new_id(), draft["patient_id"], draft["report_id"], "doctor-approved",
             approved_text, controls.get("tone"), controls.get("readability"), approved_at),
        )
    return approved_at


def list_approved_explanations(patient_id: str) -> list[dict[str, Any]]:
    with get_connection() as connection:
        return [
            dict(row)
            for row in connection.execute(
                """SELECT d.id, d.report_id, d.approved_text, d.approved_at,
                          r.title AS report_title
                   FROM explanation_drafts d
                   JOIN patient_reports r ON r.id = d.report_id
                   WHERE d.patient_id = ? AND d.status = 'approved'
                   ORDER BY d.approved_at DESC""",
                (patient_id.strip(),),
            )
        ]


def list_approved_draft_audits(patient_id: str) -> list[dict[str, Any]]:
    with get_connection() as connection:
        return [
            dict(row)
            for row in connection.execute(
                """SELECT d.id, d.raw_draft, d.approved_text, d.diff_json,
                          d.edit_tags_json, d.reference_context_json, d.doctor_id, d.approved_at,
                          r.title AS report_title
                   FROM explanation_drafts d
                   JOIN patient_reports r ON r.id = d.report_id
                   WHERE d.patient_id = ? AND d.status = 'approved'
                   ORDER BY d.approved_at DESC""",
                (patient_id.strip(),),
            )
        ]


def save_reference(title: str, publisher: str, source: str, text: str,
                   chunk_size: int = 900, overlap: int = 150,
                   reference_type: str = "medical", tone: str | None = None) -> int:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    if reference_type not in {"tone", "medical"}:
        raise ValueError("reference_type must be 'tone' or 'medical'")
    if reference_type == "tone" and not tone:
        raise ValueError("tone is required for tone references")
    if reference_type == "medical":
        tone = None
    step = max(1, chunk_size - overlap)
    chunks: list[tuple[Any, ...]] = []
    for number, start in enumerate(range(0, len(text), step)):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append((_new_id(), title.strip(), publisher.strip(), source.strip(),
                           reference_type, tone, number, chunk, _now()))
        if start + chunk_size >= len(text):
            break
    if chunks:
        with get_connection() as connection:
            connection.executemany(
                """INSERT INTO reference_chunks
                        (id, document_title, publisher, source, reference_type, tone,
                         chunk_number, chunk_text, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                chunks,
            )
    return len(chunks)


def list_reports(patient_id: str | None = None) -> list[dict[str, Any]]:
    query = "SELECT * FROM patient_reports"
    parameters: tuple[str, ...] = ()
    if patient_id:
        query += " WHERE patient_id = ?"
        parameters = (patient_id.strip(),)
    query += " ORDER BY created_at DESC"
    with get_connection() as connection:
        return [dict(row) for row in connection.execute(query, parameters)]


def list_communications(patient_id: str, report_id: str | None = None) -> list[dict[str, Any]]:
    query = "SELECT * FROM communication_records WHERE patient_id = ?"
    parameters: list[str] = [patient_id]
    if report_id:
        query += " AND report_id = ?"
        parameters.append(report_id)
    query += " ORDER BY created_at ASC"
    with get_connection() as connection:
        return [dict(row) for row in connection.execute(query, parameters)]


def list_references(reference_type: str | None = None) -> list[dict[str, Any]]:
    query = "SELECT * FROM reference_chunks"
    parameters: tuple[str, ...] = ()
    if reference_type:
        query += " WHERE reference_type = ?"
        parameters = (reference_type,)
    query += " ORDER BY created_at DESC, chunk_number"
    with get_connection() as connection:
        return [dict(row) for row in connection.execute(
            query, parameters
        )]


def delete_reference(title: str, publisher: str, source: str,
                     reference_type: str | None = None) -> int:
    query = """DELETE FROM reference_chunks
               WHERE document_title = ? AND publisher = ? AND source = ?"""
    parameters: list[str] = [title.strip(), publisher.strip(), source.strip()]
    if reference_type:
        query += " AND reference_type = ?"
        parameters.append(reference_type)
    with get_connection() as connection:
        cursor = connection.execute(query, parameters)
        return cursor.rowcount


init_database()
