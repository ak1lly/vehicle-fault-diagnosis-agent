"""Checks for the schema, the three models and the Streamlit app.

    python -m unittest discover tests
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src import paths, service
from src.models import random_forest
from src.question_bank import get_questions, get_system, system_names
from src.schema import DiagnosisRequest, FaultPrediction, build_request

APP_PATH = str(paths.ROOT / "app.py")


class QuestionBankTest(unittest.TestCase):
    """Catches typos when someone edits question_bank.json."""

    def test_references_exist(self) -> None:
        """Every id used by a fault or flowchart must be a defined question."""
        for name in system_names():
            system = get_system(name)
            flow = system["flowchart"]
            used = {item for items in system["faults"].values() for item in items}
            used |= {flow["start"], *flow["steps"]}
            used |= {branch["next"] for step in flow["steps"].values()
                     for branch in step.values() if "next" in branch}

            self.assertLessEqual(used, set(get_questions(name)), name)


class IsolatedForestTest(unittest.TestCase):
    """Base class that keeps test models away from the real artifacts folder."""

    def setUp(self) -> None:
        """
        Purpose: Redirect model files to a temporary folder.
        Args:    None.
        Returns: None.
        """
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)

        redirect = patch.object(paths, "RANDOM_FOREST_DIR", Path(folder.name))
        redirect.start()
        self.addCleanup(redirect.stop)


class SchemaTest(unittest.TestCase):
    """Invalid data must be rejected at the boundary."""

    def test_missing_answers_become_unknown(self) -> None:
        """Check that an empty request is complete and has no observations."""
        request = DiagnosisRequest("electrical")

        self.assertTrue(all(value == "unknown" for value in request.symptoms.values()))
        self.assertEqual(request.observations(), {})

    def test_invalid_input_is_rejected(self) -> None:
        """
        Purpose: Check unknown questions, bad answers and misplaced questions.
        Args:    None.
        Returns: None.
        """
        with self.assertRaises(ValueError):
            build_request("electrical", {"soft_pedal": "yes"})
        with self.assertRaises(ValueError):
            build_request("electrical", {"clicking": True})
        with self.assertRaises(ValueError):
            DiagnosisRequest("electrical", symptoms={"faulty_solenoid": "yes"})
        with self.assertRaises(ValueError):
            DiagnosisRequest("steering")

    def test_probability_range_is_enforced(self) -> None:
        """Check that a model cannot return an impossible probability."""
        with self.assertRaises(ValueError):
            FaultPrediction("battery", 1.5, "model_probability")


class ServiceTest(IsolatedForestTest):
    """The three models share one input and one output shape."""

    def test_every_model_ranks_every_fault(self) -> None:
        """
        Purpose: Run a diagnosis for each system and check the response.
        Args:    None.
        Returns: None.
        """
        for name in system_names():
            response = service.diagnose(DiagnosisRequest(name))

            self.assertEqual(set(response.results), {"bayesian", "rule_based", "random_forest"})
            for result in response.results.values():
                self.assertEqual(set(result.scores()), set(get_system(name)["faults"]))

            json.dumps(response.to_dict())

    def test_forest_is_saved_and_reloaded(self) -> None:
        """
        Purpose: Check that a model read from disk predicts the same values.
        Args:    None.
        Returns: None.
        """
        request = build_request("electrical", {"clicking": "yes"})
        first = service.predict_random_forest(request)

        second = service.predict_random_forest(request)

        # Parallel trees may add votes in another order, so compare approximately.
        for fault, score in first.scores().items():
            self.assertAlmostEqual(second.scores()[fault], score)


class AppTestCase(IsolatedForestTest):
    """The Streamlit app shows all three models."""

    def test_diagnosis_shows_random_forest(self) -> None:
        """
        Purpose: Answer a question, run the diagnosis and inspect the table.
        Args:    None.
        Returns: None.
        """
        app = AppTest.from_file(APP_PATH, default_timeout=60).run()
        app.checkbox(key="answer_electrical_clicking_yes").check().run()
        app.button(key="run_electrical").click().run()

        self.assertFalse(app.exception)
        self.assertIn("Random Forest probability", app.dataframe[0].value.columns)
        self.assertFalse(app.checkbox(key="answer_electrical_clicking_unknown").value)

        app.button(key="clear_electrical").click().run()

        self.assertEqual(len(app.dataframe), 0)
        self.assertTrue(app.checkbox(key="answer_electrical_clicking_unknown").value)


if __name__ == "__main__":
    unittest.main()
