"""Rule-based expert system: weighted IF-THEN scores and a diagnostic flowchart.

Scores are points, not probabilities.
"""

from src.question_bank import get_questions, get_system
from src.schema import DiagnosisRequest, FaultPrediction, FlowchartResult, ModelResult


def score_fault(system: str, fault: str, evidence: dict) -> FaultPrediction:
    """
    Purpose: Score one fault. Yes: add the question weight (1, or 3 for a test).
             No: subtract 1. Unknown: nothing. Two or more yes: bonus of 1.
    Args:    system: system name. fault: fault name. evidence: id to True or False.
    Returns: FaultPrediction with the rules that fired as explanation.
    """
    questions = get_questions(system)
    score, matches, reasons = 0, 0, []

    for symptom in get_system(system)["faults"][fault]:
        observed = evidence.get(symptom)

        if observed is True:
            points = questions[symptom]["weight"]
            score += points
            matches += 1
            reasons.append(f"+{points}: {symptom} present")
        elif observed is False:
            score -= 1
            reasons.append(f"-1: {symptom} absent")

    if matches >= 2:
        score += 1
        reasons.append("+1: multiple matching observations")

    return FaultPrediction(fault, score, "heuristic_score", tuple(reasons))


def follow_flowchart(request: DiagnosisRequest) -> FlowchartResult:
    """
    Purpose: Walk the flowchart while answers are known. Unknown stops the walk.
    Args:    request: the answers.
    Returns: Checks done, then either the recommended action or the next question to answer.
    """
    flow = get_system(request.system)["flowchart"]
    evidence = request.observations()
    question, trace = flow["start"], []

    while question in evidence:
        answer = "yes" if evidence[question] else "no"
        trace.append(f"{question} = {answer}")
        step = flow["steps"][question][answer]

        if "action" in step:
            return FlowchartResult(tuple(trace), step["action"], None)
        question = step["next"]

    return FlowchartResult(tuple(trace), None, question)


def predict(request: DiagnosisRequest) -> ModelResult:
    """
    Purpose: Rank faults by rule score.
    Args:    request: the answers.
    Returns: ModelResult, highest score first (ties by name).
    """
    evidence = request.observations()
    faults = get_system(request.system)["faults"]

    predictions = [score_fault(request.system, fault, evidence) for fault in faults]
    predictions.sort(key=lambda prediction: (-prediction.score, prediction.fault))

    return ModelResult("rule_based", tuple(predictions))
