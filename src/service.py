"""What the interfaces call. It forwards each request to the right model."""

from src.models import bayesian_network, random_forest, rule_based
from src.schema import DiagnosisRequest, DiagnosisResponse, ModelResult


def predict_bayesian(request: DiagnosisRequest) -> ModelResult:
    """Run the Bayesian network."""
    return bayesian_network.predict(request)


def predict_rule_based(request: DiagnosisRequest) -> ModelResult:
    """Run the rule-based system."""
    return rule_based.predict(request)


def predict_random_forest(request: DiagnosisRequest) -> ModelResult:
    """Run the Random Forest."""
    return random_forest.predict(request)


def diagnose(request: DiagnosisRequest) -> DiagnosisResponse:
    """
    Purpose: Run all three models and the flowchart on the same answers.
    Args:    request: the answers.
    Returns: DiagnosisResponse with one result per model.
    """
    results = {
        "bayesian": predict_bayesian(request),
        "rule_based": predict_rule_based(request),
        "random_forest": predict_random_forest(request),
    }
    flowchart = rule_based.follow_flowchart(request)

    return DiagnosisResponse(request.system, results, flowchart)
