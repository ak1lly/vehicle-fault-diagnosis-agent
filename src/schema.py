"""Input and output formats shared by the interfaces and all three models.

    DiagnosisRequest -> each model -> ModelResult -> DiagnosisResponse

Each class checks its own data when created (__post_init__), so bad data fails early.
"""

from dataclasses import asdict, dataclass, field

from src.question_bank import get_questions, get_system, questions_of_kind

ANSWERS = ("yes", "no", "unknown")
SCORE_TYPES = ("model_probability", "posterior_probability", "heuristic_score")


def _check_answers(system: str, kind: str, answers: dict) -> dict:
    """
    Purpose: Validate one section of answers and fill in the missing ones.
    Args:    system: system name. kind: "symptom" or "inspection". answers: id to answer.
    Returns: Every question of that kind mapped to "yes", "no" or "unknown".
    """
    expected = [question["id"] for question in questions_of_kind(system, kind)]

    wrong_ids = set(answers) - set(expected)
    if wrong_ids:
        raise ValueError(f"Not {kind} questions of {system}: {sorted(wrong_ids)}")

    wrong_values = [value for value in answers.values() if value not in ANSWERS]
    if wrong_values:
        raise ValueError(f"Answers must be one of {ANSWERS}, got {wrong_values}")

    return {key: answers.get(key, "unknown") for key in expected}


@dataclass
class DiagnosisRequest:
    """The one input every model receives."""

    system: str
    symptoms: dict = field(default_factory=dict)
    additional_checks: dict = field(default_factory=dict)

    def __post_init__(self):
        """Validate both sections."""
        self.symptoms = _check_answers(self.system, "symptom", self.symptoms)
        self.additional_checks = _check_answers(self.system, "inspection", self.additional_checks)

    def observations(self) -> dict[str, bool]:
        """Answered questions as True/False. Unknown is left out, never treated as "no"."""
        answers = {**self.symptoms, **self.additional_checks}

        return {key: value == "yes" for key, value in answers.items() if value != "unknown"}


def build_request(system: str, answers: dict) -> DiagnosisRequest:
    """
    Purpose: Build a request from one flat set of answers.
    Args:    system: system name. answers: question id to "yes", "no" or "unknown".
    Returns: A DiagnosisRequest with answers sorted into their sections.
    """
    questions = get_questions(system)

    unknown_ids = set(answers) - set(questions)
    if unknown_ids:
        raise ValueError(f"Unrecognized questions: {sorted(unknown_ids)}")

    sections = {"symptom": {}, "inspection": {}}
    for key, value in answers.items():
        sections[questions[key]["kind"]][key] = value

    return DiagnosisRequest(system, sections["symptom"], sections["inspection"])


@dataclass
class FaultPrediction:
    """One model's score for one fault."""

    fault: str
    score: float
    score_type: str
    explanation: tuple = ()

    def __post_init__(self):
        """Check the score type, and that probabilities are between 0 and 1."""
        if self.score_type not in SCORE_TYPES:
            raise ValueError(f"Unknown score type: {self.score_type}")

        if self.score_type != "heuristic_score" and not 0 <= self.score <= 1:
            raise ValueError(f"Probability of {self.fault} is outside 0..1: {self.score}")


@dataclass
class ModelResult:
    """The one output shape every model produces."""

    model: str
    ranking: tuple
    note: str = ""

    def scores(self) -> dict[str, float]:
        """Fault name to score, in ranking order."""
        return {prediction.fault: prediction.score for prediction in self.ranking}


@dataclass
class FlowchartResult:
    """Where the diagnostic flowchart ended."""

    trace: tuple
    action: str | None
    next_check: str | None


@dataclass
class DiagnosisResponse:
    """All model results for one request."""

    system: str
    results: dict
    flowchart: FlowchartResult

    def __post_init__(self):
        """Check that every model scored exactly the faults of the system."""
        expected = set(get_system(self.system)["faults"])

        for name, result in self.results.items():
            if set(result.scores()) != expected:
                raise ValueError(f"{name} did not rank the faults of {self.system}")

    def to_dict(self) -> dict:
        """Plain dictionary for the JSON download."""
        return asdict(self)
