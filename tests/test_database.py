import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from clinical_workflow import extract_review_flags, retrieve_relevant_references


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_database_path = os.environ.get("DATABASE_PATH")
        self.original_database_backend = os.environ.get("DATABASE_BACKEND")
        os.environ["DATABASE_PATH"] = str(Path(self.temp_dir.name) / "test.db")
        os.environ["DATABASE_BACKEND"] = "sqlite"
        import database
        self.database = database
        database.init_database()

    def tearDown(self):
        self.temp_dir.cleanup()
        if self.original_database_path is None:
            os.environ.pop("DATABASE_PATH", None)
        else:
            os.environ["DATABASE_PATH"] = self.original_database_path
        if self.original_database_backend is None:
            os.environ.pop("DATABASE_BACKEND", None)
        else:
            os.environ["DATABASE_BACKEND"] = self.original_database_backend

    def test_report_and_communication_are_persisted(self):
        report_id = self.database.save_patient_report("PT-1", "CBC", "Hemoglobin 12")
        self.database.save_communication("PT-1", report_id, "assistant", "Please discuss this with your doctor.", "專業簡潔", "Primary and below")
        self.assertEqual(self.database.list_reports("PT-1")[0]["id"], report_id)
        self.assertEqual(len(self.database.list_communications("PT-1", report_id)), 1)

    def test_deleting_report_removes_linked_drafts_and_communications(self):
        report_id = self.database.save_patient_report("PT-1", "CBC", "Potassium high")
        self.database.save_explanation_draft(
            "PT-1", report_id, {}, "Pending draft", [], "local-grounded-demo"
        )
        approved_draft_id = self.database.save_explanation_draft(
            "PT-1", report_id, {}, "Approved draft", [], "local-grounded-demo"
        )
        self.database.approve_explanation_draft(
            approved_draft_id, "Approved explanation", [], "DR-1"
        )

        deleted = self.database.delete_patient_report("PT-1", report_id)

        self.assertEqual(
            deleted, {"reports": 1, "drafts": 2, "communications": 1}
        )
        self.assertEqual(self.database.list_reports("PT-1"), [])
        self.assertEqual(self.database.list_explanation_drafts("PT-1"), [])
        self.assertEqual(self.database.list_approved_explanations("PT-1"), [])
        self.assertEqual(self.database.list_communications("PT-1"), [])

    def test_deleting_report_requires_patient_ownership(self):
        report_id = self.database.save_patient_report("PT-1", "CBC", "Potassium high")

        with self.assertRaisesRegex(ValueError, "does not belong"):
            self.database.delete_patient_report("PT-2", report_id)

        self.assertEqual(self.database.list_reports("PT-1")[0]["id"], report_id)

    def test_reference_is_chunked_with_overlap(self):
        count = self.database.save_reference("Guide", "Clinic", "section 1", "blood pressure " * 100, chunk_size=100, overlap=20)
        self.assertGreater(count, 1)
        self.assertEqual(len(self.database.list_references()), count)

    def test_references_are_separated_by_type(self):
        self.database.save_reference(
            "Style guide", "Clinic", "section 1", "warm and reassuring",
            reference_type="tone", tone="Informative",
        )
        self.database.save_reference("Medical guide", "Clinic", "section 1", "blood pressure", reference_type="medical")
        self.assertEqual(len(self.database.list_references("tone")), 1)
        self.assertEqual(len(self.database.list_references("medical")), 1)

    def test_tone_reference_is_saved_with_tone(self):
        self.database.save_reference(
            "Deliberative guide", "Clinic", "section 1", "options and trade-offs",
            reference_type="tone", tone="Deliberative",
        )
        reference = self.database.list_references("tone")[0]
        self.assertEqual(reference["tone"], "Deliberative")

    def test_reference_can_be_deleted_with_all_chunks(self):
        self.database.save_reference("Guide", "Clinic", "section 1", "blood pressure " * 100, chunk_size=100, overlap=20)
        deleted = self.database.delete_reference("Guide", "Clinic", "section 1", "medical")
        self.assertGreater(deleted, 1)
        self.assertEqual(self.database.list_references(), [])

    def test_reference_chunk_settings_are_validated(self):
        with self.assertRaises(ValueError):
            self.database.save_reference("Guide", "Clinic", "section 1", "text", chunk_size=0)
        with self.assertRaises(ValueError):
            self.database.save_reference("Guide", "Clinic", "section 1", "text", overlap=-1)
        with self.assertRaises(ValueError):
            self.database.save_reference("Guide", "Clinic", "section 1", "text", chunk_size=100, overlap=100)

    def test_database_initializes_query_indexes(self):
        with self.database.get_connection() as connection:
            indexes = {
                row["name"]
                for table in ("patient_reports", "communication_records", "reference_chunks")
                for row in connection.execute(f"PRAGMA index_list({table})")
            }
        self.assertIn("idx_patient_reports_patient_created", indexes)
        self.assertIn("idx_communication_patient_report_created", indexes)
        self.assertIn("idx_reference_type_created_chunk", indexes)

    def test_azure_backend_requires_a_connection_string(self):
        with patch.dict(os.environ, {
            "DATABASE_BACKEND": "azure_sql",
            "AZURE_SQL_CONNECTION_STRING": "",
        }):
            with self.assertRaisesRegex(RuntimeError, "AZURE_SQL_CONNECTION_STRING"):
                with self.database.get_connection():
                    pass

    def test_sql_server_adapter_returns_mapping_rows(self):
        cursor = Mock()
        cursor.description = [("patient_id",), ("title",)]
        cursor.fetchone.return_value = ("PT-1", "CBC")
        raw_connection = Mock()
        raw_connection.cursor.return_value = cursor
        connection = self.database._SqlServerConnection(raw_connection)

        row = connection.execute(
            "SELECT patient_id, title FROM patient_reports WHERE patient_id = ?",
            ("PT-1",),
        ).fetchone()

        self.assertEqual(row, {"patient_id": "PT-1", "title": "CBC"})
        cursor.execute.assert_called_once()

    def test_draft_is_hidden_until_approved_and_audit_is_saved(self):
        report_id = self.database.save_patient_report("PT-1", "CBC", "Potassium high")
        draft_id = self.database.save_explanation_draft(
            "PT-1",
            report_id,
            {"tone": "Informative", "readability": "Primary and below"},
            "Potassium is high.",
            ["Review cue found"],
            "local-grounded-demo",
            [{
                "document_title": "Clinical guide",
                "chunk_number": 1,
                "chunk_text": "Potassium levels and reference ranges.",
            }],
        )
        self.assertEqual(len(self.database.list_explanation_drafts("PT-1")), 1)
        self.assertEqual(self.database.list_approved_explanations("PT-1"), [])

        self.database.approve_explanation_draft(
            draft_id, "Potassium is reported as high.", ["Clinical wording corrected"], "DR-1"
        )
        self.assertEqual(
            self.database.list_approved_explanations("PT-1")[0]["approved_text"],
            "Potassium is reported as high.",
        )
        with self.database.get_connection() as connection:
            saved = connection.execute(
                "SELECT raw_draft, approved_text, diff_json, edit_tags_json, "
                "reference_context_json "
                "FROM explanation_drafts WHERE id = ?",
                (draft_id,),
            ).fetchone()
        self.assertEqual(saved["raw_draft"], "Potassium is high.")
        self.assertEqual(saved["approved_text"], "Potassium is reported as high.")
        self.assertTrue(json.loads(saved["diff_json"]))
        self.assertEqual(json.loads(saved["edit_tags_json"]), ["Clinical wording corrected"])
        self.assertEqual(
            json.loads(saved["reference_context_json"]),
            [{
                "document_title": "Clinical guide",
                "chunk_number": 1,
                "chunk_text": "Potassium levels and reference ranges.",
            }],
        )

    def test_draft_cannot_be_approved_twice_or_for_another_patient(self):
        report_id = self.database.save_patient_report("PT-1", "CBC", "Hemoglobin 12")
        with self.assertRaises(ValueError):
            self.database.save_explanation_draft(
                "PT-2", report_id, {}, "Draft", [], "local-grounded-demo"
            )
        draft_id = self.database.save_explanation_draft(
            "PT-1", report_id, {}, "Draft", [], "local-grounded-demo"
        )
        self.database.approve_explanation_draft(draft_id, "Approved", [], "DR-1")
        with self.assertRaises(ValueError):
            self.database.approve_explanation_draft(draft_id, "Changed", [], "DR-1")

    def test_only_unapproved_drafts_can_be_deleted(self):
        report_id = self.database.save_patient_report("PT-1", "CBC", "Hemoglobin 12")
        draft_id = self.database.save_explanation_draft(
            "PT-1", report_id, {}, "Draft", [], "local-grounded-demo"
        )

        with self.assertRaisesRegex(ValueError, "does not belong"):
            self.database.delete_explanation_draft("PT-2", draft_id)
        self.database.delete_explanation_draft("PT-1", draft_id)
        self.assertEqual(self.database.list_explanation_drafts("PT-1"), [])

        approved_id = self.database.save_explanation_draft(
            "PT-1", report_id, {}, "Approved", [], "local-grounded-demo"
        )
        self.database.approve_explanation_draft(approved_id, "Approved", [], "DR-1")
        with self.assertRaisesRegex(ValueError, "unapproved"):
            self.database.delete_explanation_draft("PT-1", approved_id)
        self.assertEqual(len(self.database.list_approved_explanations("PT-1")), 1)


class ReviewFlagTests(unittest.TestCase):
    def test_flags_report_markers_and_keyword_missing_context(self):
        flags = extract_review_flags(
            "Potassium: 5.8 high\nReference range: 3.5-5.1 mmol/L"
        )
        self.assertTrue(any("high" in flag for flag in flags))
        self.assertTrue(any("symptoms or reason for testing" in flag for flag in flags))
        self.assertTrue(any("Automated text flags are incomplete" in flag for flag in flags))

    def test_no_marker_is_not_described_as_normal(self):
        flags = extract_review_flags("Hemoglobin: 12 g/dL")
        self.assertTrue(any("does not mean the results are normal" in flag for flag in flags))

    def test_out_of_interval_value_is_flagged_using_reported_range(self):
        flags = extract_review_flags("Potassium: 5.8 (3.5-5.1 mmol/L)")
        self.assertTrue(any("outside the interval printed" in flag for flag in flags))


class ReferenceRetrievalTests(unittest.TestCase):
    def test_retriever_ranks_relevant_passages_and_omits_unrelated_ones(self):
        references = [
            {
                "document_title": "Potassium guide",
                "chunk_number": 0,
                "chunk_text": "Potassium levels and elevated potassium results.",
            },
            {
                "document_title": "Knee imaging guide",
                "chunk_number": 0,
                "chunk_text": "MRI findings for meniscus and ligaments.",
            },
        ]

        results = retrieve_relevant_references(
            "Potassium is elevated.", references, max_results=1
        )

        self.assertEqual([item["document_title"] for item in results], ["Potassium guide"])

    def test_retriever_returns_no_passages_without_shared_terms(self):
        references = [{
            "document_title": "Knee imaging guide",
            "chunk_number": 0,
            "chunk_text": "MRI findings for meniscus and ligaments.",
        }]

        self.assertEqual(
            retrieve_relevant_references("Potassium is elevated.", references), []
        )


if __name__ == "__main__":
    unittest.main()
