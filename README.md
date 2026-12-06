# Vehicle Fault Diagnosis Agent

### 1. Background and Objectives
Modern vehicles consist of interconnected systems, including electrical, cooling, and transmission
systems, where multiple faults can produce similar symptoms, making accurate diagnosis challenging.
Artificial Intelligence offers different approaches to address this problem: Rule-Based Expert Systems
apply predefined diagnostic rules, Bayesian Networks use probabilistic reasoning to estimate potential
faults under uncertainty, and Machine Learning models such as Random Forests learn patterns from
diagnostic data to predict faults. This project aims to develop and compare these three approaches for
multi-system automotive fault diagnosis, evaluating their diagnostic performance, ability to handle
incomplete or ambiguous information, and interpretability. The goal is to identify the strengths and
limitations of each approach and determine the conditions under which each is most suitable.

### 2. Proposed artificial intelligence methods
+ Rule-based: Implement transparent IF-THEN rules that associate combinations of symptoms with
candidate faults. Where multiple rules fire, use predefined priority or scoring rules to produce a
ranked diagnosis.

+ Bayesian network: Represent battery, alternator, and starter condition as binary fault variables,
with observable nodes for difficulty starting, dim headlights, dashboard charging warning, and a
clicking sound when starting. Specify a small directed acyclic graph and conditional probability
tables (CPTs). Implement exact inference by enumeration (or variable elimination) to calculate
posterior fault probabilities as positive or negative observations are added. Multiple faults may
coexist.

+ Machine Learning Model: A supervised machine learning model, Random Forest Classifier, will
be used. It is a robust ensemble learning method that builds numerous decision trees during
training and outputs the majority class, making it highly effective at handling complex non-linear
patterns while preventing overfitting.


# How a diagnosis works

```mermaid
flowchart LR
    UI["Streamlit or main.py"] -->|DiagnosisRequest| S["service.diagnose"]
    S --> B["Bayesian network"]
    S --> R["Rule-based"]
    S --> F["Random Forest"]
    S --> C["Flowchart check"]
    B --> O["DiagnosisResponse"]
    R --> O
    F --> O
    C --> O
    O --> UI
```

1. When you click **Run diagnosis**, `ui/checklist.py` reads the ticked boxes into a
   `DiagnosisRequest`.
2. `ui/diagnose_tab.py` passes it to `service.diagnose`.
3. The service calls each model's `predict` with that same request, one after the other, then walks
   the flowchart.
4. Each model returns a `ModelResult`. The service puts them in one `DiagnosisResponse`.
5. `ui/results.py` draws the table, charts and recommendation from the response.

**Input** (`DiagnosisRequest`): `system`, `symptoms`, `additional_checks` (the inspection
findings). Each answer is `"yes"`, `"no"` or `"unknown"`. Anything else raises `ValueError`.

**Output** (`ModelResult`, one per model): `model`, `ranking`, `note`. Each ranking entry has
`fault`, `score`, `score_type` and `explanation`.

```python
from src import service
from src.schema import build_request

request = build_request("electrical", {"clicking": "yes"})
result = service.predict_bayesian(request)
```

## Bayesian network

```mermaid
flowchart LR
    A["Yes and No answers"] --> B["Try every combination of faults"]
    B --> C["Weigh each: prior x chance of the answers"]
    C --> D["Probability of each fault"]
```

Code: `src/models/bayesian_network.py`.

+ Each fault starts at 8% (prior). A present fault shows a linked symptom 80% of the time, and a
  symptom can appear with no fault 2% of the time (leak). These are assumptions we chose.
+ Electrical has 4 faults, so there are 2 x 2 x 2 x 2 = 16 combinations to weigh.
+ A fault's probability is the weight of the combinations containing it, divided by the total.
+ Unknown answers are skipped.

## Rule-based

```mermaid
flowchart LR
    A["Answers"] --> B["For each fault, check its observations"]
    B --> C["Yes: +1, or +3 for a test<br/>No: -1<br/>Unknown: 0"]
    C --> D["Bonus +1 if two or more Yes"]
    D --> E["Sort by score"]
```

Code: `src/models/rule_based.py`.

The flowchart is separate from the score. It asks one inspection question at a time and stops at the
first action, or at the first unknown answer. For electrical:

```mermaid
flowchart TD
    T{"Terminals corroded?"} -->|yes| A1["Clean battery terminals"]
    T -->|no| V{"Battery voltage low?"}
    V -->|yes| A2["Charge or replace battery"]
    V -->|no| O{"Alternator output low?"}
    O -->|yes| A3["Check or replace alternator"]
    O -->|no| A4["No further action"]
```

## Random Forest

```mermaid
flowchart LR
    M{"Saved model?"} -->|no| T["Train on 2000 simulated cases"]
    M -->|yes| L["Load it"]
    T --> P["Encode answers: yes 1, no 0, unknown -1"]
    L --> P
    P --> V["200 trees give a probability per fault"]
```

Code: `src/models/random_forest.py`.

## Example: Yes to every electrical question

| Fault | Bayesian | Random Forest | Rule score |
|-------|----------|---------------|------------|
| Alternator | 99.6% | 70.5% | +9 |
| Starter | 98.0% | 51.8% | +6 |
| Battery | 86.0% | 53.8% | +7 |
| Fuse | 10.8% | 12.3% | +1 |

+ **Rule score for alternator:** charging warning +1, dim headlights +1, low battery voltage +3,
  low alternator output +3, bonus +1, total 9.
+ **Terminals corroded** is not used by any score. It is the flowchart's first question, and since it
  is yes, the recommendation is "Clean battery terminals".
+ The models can order faults differently (starter and battery above). That is what the project
  compares.
+ Random Forest numbers assume the default simulated model.

# Question bank

`data/knowledge/question_bank.json` is the only place that defines systems, questions, which
observations point to which fault, rule weights and flowcharts. All three models read it, so no
model has its own questions.

+ `kind`: `symptom` or `inspection` (which section of the form it appears in).
+ `weight`: points the rule-based model adds when the answer is yes.
+ A question that no fault lists (for example `terminals_corroded`) only steers the flowchart.

# Random Forest training data

The forest in the app learns from **2000 simulated cases per vehicle system**. Each case is one
imaginary vehicle with its answers and its true faults. For electrical (some columns shown):

| Clicking | Dim headlights | Low battery voltage | ... | Battery | Alternator | Starter | Fuse |
|----------|----------------|---------------------|-----|---------|------------|---------|------|
| unknown | no | yes | ... | 0 | 1 | 0 | 0 |
| no | no | no | ... | 0 | 0 | 0 | 0 |
| yes | yes | yes | ... | 1 | 0 | 0 | 0 |

The table is an illustration. On the left are the inputs (**X**): one column per question, answered
yes, no or unknown. On the right are the labels (**y**): one column per fault, 1 if present.

```mermaid
flowchart LR
    A["Pick which faults are present"] --> B["Pick symptoms those faults would cause"]
    B --> C["Hide 25% of the answers"]
    C --> D["Repeat 2000 times, then train 200 trees"]
```

## Why it is set up this way

+ **Several faults at once:** this is **multi-label classification**. Multi-class would pick exactly
  one fault per vehicle. Here each fault gets its own yes or no and its own probability, so a vehicle
  can have none, one or several. The probabilities therefore do not add up to 100%.
+ **Why simulated:** training needs vehicles with known faults, described by the same questions the
  app asks. The fault catalogue describes faults, not individual vehicles.
+ **Why hide answers:** users often leave questions Unknown, so the forest has to learn from
  incomplete cases.
+ **Limitation:** the cases follow the Bayesian network's assumed probabilities, so results on them
  are not independent evidence of real world accuracy.

The 2000 is a setting (`SIMULATED_CASES`). The trained model is saved in `artifacts/random_forest/`;
delete that folder to retrain, for example after changing the question bank.

# Setup

Run every command from the project root.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Type `deactivate` to leave the virtual environment.

# Run

| Task | Command |
|------|---------|
| Web app | `streamlit run app.py` |
| Command line diagnosis | `python main.py --domain electrical` |
| Generate simulated cases | `python main.py --domain brakes --generate 100 --output cases.csv` |
| Audit the catalogue | `python main.py --validate-dataset` |
| Tests | `python -m unittest discover tests` |

# Project layout

```
app.py                  Streamlit entry point
main.py                 Command line entry point
ui/                     Streamlit views only (no model logic)
src/
  schema.py             Input and output formats, validated when created
  service.py            What the interfaces call
  question_bank.py      Reads the question bank
  catalogue.py          Fault catalogue access
  paths.py              All file locations
  models/               bayesian_network.py, rule_based.py, random_forest.py
data/
  knowledge/            question_bank.json
  catalogue/            Source and expanded fault catalogues
  cases/                Sample cases (electrical only, not used by the app)
  flowcharts/           Flowchart images
notebooks/              Experiments, not used by the app
tests/                  Automated checks
docs/                   Proposal
artifacts/              Trained models (generated, not committed)
```
