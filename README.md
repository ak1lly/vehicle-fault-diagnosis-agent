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
+ Rule-based: Implement transparent IF-THEN rules that associate combinations of symptoms with candidate faults. Where multiple rules fire, use predefined priority or scoring rules to produce a 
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


# RUN Code

## 1. Set Up and Activating a Python Virtual Environment (`venv`)

### i. Navigate Project Directory
Open your terminal and move into the root folder of your project:
```bash
cd vehicle-fault-diagnosis-agent
```

### ii. Activate virtual env

```bash
# Windows
.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate
```

### iii. To deactivate
```bash
deactivate
```

## 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```