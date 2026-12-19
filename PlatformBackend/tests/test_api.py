import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["JWT_SECRET"] = "test-key-not-for-deployment"
os.environ["SEED_DEMO_USERS"] = "true"

from fastapi.testclient import TestClient

import knowledge
import main
from prediction import AttritionProfile, predict
from main import app


class BackendApiTests(unittest.TestCase):
    profile = {
        "BusinessTravel": "Travel_Rarely",
        "Department": "Research & Development",
        "DistanceFromHome": 5,
        "Education": 3,
        "EducationField": "Life Sciences",
        "JobLevel": 2,
        "JobRole": "Research Scientist",
        "MonthlyIncome": 5000,
        "NumCompaniesWorked": 2,
        "PercentSalaryHike": 15,
        "StockOptionLevel": 1,
        "TotalWorkingYears": 8,
        "TrainingTimesLastYear": 2,
        "YearsAtCompany": 4,
        "YearsSinceLastPromotion": 1,
        "YearsWithCurrManager": 2,
        "JobInvolvement": 3,
        "PerformanceRating": 3,
        "EnvironmentSatisfaction": 3,
        "JobSatisfaction": 3,
        "WorkLifeBalance": 3,
        "AvgWorkHours": 8.0,
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_context.__exit__(None, None, None)

    def login(self, email: str, password: str) -> dict[str, str]:
        response = self.client.post(
            "/api/auth/login", json={"email": email, "password": password}
        )
        self.assertEqual(response.status_code, 200, response.text)
        return {"Authorization": f"Bearer {response.json()['access_token']}"}

    def test_chat_and_documents_require_authentication(self) -> None:
        self.assertEqual(self.client.get("/api/documents").status_code, 401)
        self.assertEqual(self.client.post("/api/chat", json={"message": "Hello"}).status_code, 401)

    def test_health_reports_database_and_model_file(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["database"], "connected")
        self.assertTrue(response.json()["model_file_available"])

    def test_sales_cannot_use_hr_model(self) -> None:
        headers = self.login("sales@humanforyou.local", "SalesDemo123!")
        self.assertEqual(self.client.get("/api/hr/model-card", headers=headers).status_code, 403)

    def test_hr_can_run_synthetic_profile_through_saved_model(self) -> None:
        headers = self.login("hr@humanforyou.local", "HrDemo123!")
        response = self.client.post(
            "/api/hr/attrition/predict",
            headers=headers,
            json=self.profile,
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertGreaterEqual(result["probability"], 0)
        self.assertLessEqual(result["probability"], 1)
        self.assertTrue(result["scenario_only"])
        self.assertIn("not a finding about a real employee", result["notice"])

    def test_hr_chat_routes_attrition_requests_to_safe_input_choices(self) -> None:
        headers = self.login("hr@humanforyou.local", "HrDemo123!")
        with patch.object(main, "_ollama_chat", side_effect=AssertionError("not a chat turn")):
            response = self.client.post(
                "/api/chat",
                headers=headers,
                json={"message": "Can you predict if an employee will stay or leave?"},
            )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn(main.HR_ATTRITION_ACTION_MARKER, result["answer"])
        self.assertIn("fictional profile scenario", result["answer"])
        self.assertIn("no row-level scores", result["answer"])

    def test_chat_scenario_returns_model_result_in_conversation(self) -> None:
        headers = self.login("hr@humanforyou.local", "HrDemo123!")
        response = self.client.post(
            "/api/hr/attrition/chat-scenario",
            headers=headers,
            json={"profile": self.profile},
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn("Fictional scenario result", result["answer"])
        expected = predict(AttritionProfile.model_validate(self.profile))
        self.assertIn(
            f"{expected['probability'] * 100:.1f}%", result["answer"]
        )
        self.assertIn("not a finding about a real employee", result["answer"])
        detail = self.client.get(
            f"/api/chats/{result['conversation_id']}", headers=headers
        )
        self.assertEqual(detail.status_code, 200, detail.text)
        messages = detail.json()["messages"]
        self.assertEqual(len(messages), 2)
        self.assertNotIn("MonthlyIncome", messages[0]["content"])

    def test_anonymized_cohort_chat_returns_aggregate_only(self) -> None:
        headers = self.login("hr@humanforyou.local", "HrDemo123!")
        fields = list(AttritionProfile.model_fields)
        row = [str(self.profile[field]) for field in fields]
        csv_content = "\ufeff" + ",".join(fields) + "\n" + "\n".join(
            ",".join(row) for _ in range(main.MIN_COHORT_SIZE)
        )
        response = self.client.post(
            "/api/hr/attrition/chat-cohort",
            headers=headers,
            json={"csv_content": csv_content},
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn(f"Profiles analyzed: {main.MIN_COHORT_SIZE}", result["answer"])
        self.assertIn("Mean model-estimated probability", result["answer"])
        self.assertIn("No row-level scores are returned or stored", result["answer"])
        self.assertNotIn("individual_results", result)

        detail = self.client.get(
            f"/api/chats/{result['conversation_id']}", headers=headers
        )
        self.assertEqual(detail.status_code, 200, detail.text)
        messages = detail.json()["messages"]
        self.assertEqual(len(messages), 2)
        self.assertIn("anonymized cohort", messages[0]["content"])
        self.assertNotIn("MonthlyIncome", messages[0]["content"])

    def test_cohort_upload_rejects_identifiers_and_small_groups(self) -> None:
        headers = self.login("hr@humanforyou.local", "HrDemo123!")
        fields = list(AttritionProfile.model_fields)
        row = [str(self.profile[field]) for field in fields]
        with_identifier = ",".join(fields + ["EmployeeID"]) + "\n" + ",".join(
            row + ["123"]
        )
        response = self.client.post(
            "/api/hr/attrition/chat-cohort",
            headers=headers,
            json={"csv_content": with_identifier},
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn("EmployeeID", response.json()["detail"])

        too_small = ",".join(fields) + "\n" + ",".join(row)
        response = self.client.post(
            "/api/hr/attrition/chat-cohort",
            headers=headers,
            json={"csv_content": too_small},
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn(str(main.MIN_COHORT_SIZE), response.json()["detail"])

    def test_sales_retrieval_cannot_access_hr_documents(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "sales").mkdir()
            (root / "hr").mkdir()
            (root / "sales" / "product.md").write_text(
                "Manufacturing process for the demonstration product.", encoding="utf-8"
            )
            (root / "hr" / "private.txt").write_text(
                "Private HR document.", encoding="utf-8"
            )
            with patch.object(knowledge, "KNOWLEDGE_DIR", root):
                docs = knowledge.list_documents("sales")
                self.assertEqual([doc["document_id"] for doc in docs], ["sales/product.md"])
                with self.assertRaises(HTTPException) as error:
                    knowledge.resolve_document("hr/private.txt", "sales")
                self.assertEqual(error.exception.status_code, 404)

    def test_bundled_fictional_documents_are_searchable_by_role(self) -> None:
        sales_docs = knowledge.list_documents("sales")
        self.assertIn(
            "shared/company-profile.md",
            [document["document_id"] for document in sales_docs],
        )
        self.assertIn(
            "sales/product-catalog.md",
            [document["document_id"] for document in sales_docs],
        )
        self.assertNotIn(
            "hr/employee-handbook.md",
            [document["document_id"] for document in sales_docs],
        )

        citations = knowledge.retrieve(
            "What materials and assembly process are used for TimePoint T2?",
            "sales",
        )
        self.assertTrue(citations)
        self.assertEqual(citations[0]["document_id"], "sales/product-catalog.md")

        hr_citations = knowledge.retrieve("What is the fictional leave allowance?", "hr")
        self.assertTrue(
            any(
                citation["document_id"] == "hr/employee-handbook.md"
                for citation in hr_citations
            )
        )

    def test_chat_returns_and_persists_local_document_citations(self) -> None:
        headers = self.login("sales@humanforyou.local", "SalesDemo123!")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "sales").mkdir()
            (root / "sales" / "product.md").write_text(
                "The demonstration product is manufactured using a sterile process.",
                encoding="utf-8",
            )
            with (
                patch.object(knowledge, "KNOWLEDGE_DIR", root),
                patch.object(main, "_ollama_chat", return_value="The process is sterile [1]."),
            ):
                response = self.client.post(
                    "/api/chat",
                    headers=headers,
                    json={"message": "How is the product manufactured?"},
                )
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result["citations"][0]["document_id"], "sales/product.md")
                detail = self.client.get(
                    f"/api/chats/{result['conversation_id']}", headers=headers
                )
                self.assertEqual(detail.status_code, 200, detail.text)
                self.assertEqual(detail.json()["messages"][1]["citations"][0]["name"], "product.md")

    def test_prediction_rejects_sensitive_or_unknown_fields(self) -> None:
        headers = self.login("hr@humanforyou.local", "HrDemo123!")
        response = self.client.post(
            "/api/hr/attrition/predict",
            headers=headers,
            json={**self.profile, "EmployeeID": 1},
        )
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
