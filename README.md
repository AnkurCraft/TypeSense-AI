# TypeSense-AI
### Exploring Cognitive-State Estimation Through Typing Dynamics

<p align="center">
  <strong>An Experimental Machine Learning Approach to Keystroke Behaviour Analysis</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Machine%20Learning-XGBoost-orange" alt="Machine Learning">
  <img src="https://img.shields.io/badge/Framework-Flask-black?logo=flask" alt="Flask">
  <img src="https://img.shields.io/badge/Project-Research%20Prototype-purple" alt="Research Prototype">
</p>

---

## Overview

**TypeSense-AI** is an experimental machine learning project that investigates whether patterns in everyday typing behaviour can provide useful behavioural indicators associated with cognitive states.

The system captures keystroke dynamics, extracts statistical and behavioural features, and uses an **XGBoost classification model** to estimate one of three experimental cognitive-state categories:

- **Low**
- **Medium**
- **High**

Rather than relying on cameras, wearable sensors, or additional hardware, TypeSense-AI explores keyboard interaction as a potential source of behavioural information.

The project combines machine learning, behavioural data analysis, and human-computer interaction to explore a non-intrusive approach to cognitive-state estimation.

> **Important:** TypeSense-AI is an experimental research prototype. Its predictions are not clinically validated and must not be used for medical diagnosis, psychological assessment, or consequential decisions.

## Key Features

- **Keystroke Dynamics Collection:** Captures keyboard interaction events and their timing.
- **Behavioural Feature Extraction:** Derives typing-related statistical features.
- **Machine Learning Classification:** Uses an XGBoost classifier to estimate experimental state categories.
- **Real-Time Interaction:** Provides a browser-based typing interface connected to a Python backend.
- **Data Analysis:** Supports structured data processing and model experimentation.
- **Modular Architecture:** Separates event collection, feature extraction, model training, and prediction.

## How It Works

TypeSense-AI follows a data-processing and machine-learning workflow.

```mermaid
flowchart TD
    A["User Types in Browser"] --> B["Keystroke Event Collection"]
    B --> C["Timing and Behavioural Data"]
    C --> D["Feature Extraction"]
    D --> E["Feature Vector"]
    E --> F["Trained XGBoost Model"]
    F --> G["Predicted Category"]
    G --> H["Web Interface"]
```

### Workflow

1. **Input Collection:** The user types into the application's text interface.
2. **Event Capture:** JavaScript records relevant keyboard events and timestamps.
3. **Feature Extraction:** The collected events are processed into numerical features.
4. **Model Inference:** The extracted feature vector is passed to the trained XGBoost classifier.
5. **Prediction:** The model returns an estimated category: Low, Medium, or High.
6. **Result Display:** The application presents the prediction through its interface.

## Behavioural Features

The model uses typing-related measurements to represent different aspects of keyboard interaction.

| Feature | Description |
|---|---|
| WPM | Estimated words typed per minute |
| Average Hold Time | Average duration a key remains pressed |
| Average Flight Time | Average interval between consecutive keystrokes |
| Backspace Rate | Frequency of backspace usage |
| Pause Rate | Frequency or proportion of typing pauses |
| Hold-Time Variability | Variation in key-hold durations |
| Flight-Time Variability | Variation in intervals between keystrokes |

These features represent different dimensions of typing behaviour. Their relationship with cognitive states requires further investigation using larger, appropriately labelled datasets.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and machine-learning logic |
| XGBoost | Classification model |
| Scikit-learn | Machine-learning utilities and evaluation |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Flask | Web application backend |
| JavaScript | Browser-side keyboard event collection |
| HTML & CSS | User interface |
| Streamlit | Data analysis and dashboard interface |

## Project Structure

The following represents the known project organisation. Verify filenames against the current repository if the implementation has changed.

```text
TypeSense-AI/
│
├── models/
│   ├── train_model.py
│   ├── predict.py
│   ├── live_predict.py
│   ├── typesense_xgb_model.pkl
│   └── label_encoder.pkl
│
├── logger.py
├── feature_extraction.py
├── dataset.csv
├── latest_features.csv
│
├── app.py
├── web_app.py
│
├── README.md
└── requirements.txt
```

## Installation and Setup

### Prerequisites

- Python 3.x
- pip
- Git
- A modern web browser

### 1. Clone the Repository

```bash
git clone https://github.com/AnkurCraft/TypeSense-AI.git
```

```bash
cd TypeSense-AI
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

If the repository contains `requirements.txt`:

```bash
pip install -r requirements.txt
```

Otherwise, install the core packages:

```bash
pip install flask pandas numpy scikit-learn xgboost streamlit
```

## Running the Application

### Browser-Based Application

Start the Flask application:

```bash
python web_app.py
```

Open the local address shown in the terminal, typically:

```text
http://127.0.0.1:5000
```

### Data Analysis Dashboard

If the Streamlit dashboard is included:

```bash
streamlit run app.py
```

Use the application corresponding to the functionality you want to explore.

## Model Training

The project includes a model-training workflow using XGBoost.

To train the model, run:

```bash
python models/train_model.py
```

The training workflow is intended to:

1. Load the available labelled dataset.
2. Separate behavioural features from target labels.
3. Prepare the data for model training.
4. Train an XGBoost classifier.
5. Evaluate the trained model.
6. Save the trained model and label encoder for subsequent predictions.

**Note:** The exact training and evaluation procedure should be checked in the current implementation before interpreting any reported performance.

## Prediction

The prediction workflow uses extracted typing features as input to the trained model.

The expected input consists of numerical behavioural measurements, and the model produces a category from its configured label set.

The prediction result is an experimental classification, not a measurement of a person's actual cognitive condition.

## Research Motivation

Human-computer interaction produces behavioural signals that may contain information about how people interact with digital systems.

Keystroke dynamics is one potential source of such information. Typing speed, pauses, key-hold duration, and timing variability can be studied to understand patterns in user interaction.

TypeSense-AI explores this idea through machine learning, with the broader objective of investigating whether behavioural interaction data can support non-intrusive cognitive-state research.

## Limitations and Scientific Considerations

The current project should be interpreted within its experimental limitations.

- **Dataset Size:** The initial labelled dataset is very small and is insufficient to establish generalisable model performance.
- **Synthetic Data:** Synthetic augmentation, if used, does not replace independently collected real-world observations.
- **Label Reliability:** Low, Medium, and High are experimental categories, not clinically established cognitive-state labels.
- **Individual Differences:** Typing behaviour varies with typing experience, keyboard hardware, language, accessibility needs, and personal habits.
- **Contextual Factors:** Fatigue, workload, distraction, stress, and other factors may influence typing behaviour in different ways.
- **Model Generalisation:** Performance on a small dataset does not establish reliability for unseen users or real-world conditions.
- **Privacy:** Keystroke timing and behavioural data can be sensitive. Data collection should be transparent, limited to the intended purpose, and handled securely.

No clinical or diagnostic conclusions should be drawn from the current model.

## Future Improvements

Potential research and engineering directions include:

- Collecting larger, diverse, participant-consented datasets.
- Establishing reliable experimental labelling protocols.
- Conducting participant-independent and cross-validation experiments.
- Comparing XGBoost with other machine-learning approaches.
- Investigating feature importance and model explainability.
- Improving real-time event processing and feature reliability.
- Studying individual typing baselines and temporal changes.
- Evaluating robustness across devices, keyboards, and typing styles.
- Strengthening data privacy and secure storage.
- Exploring multimodal behavioural analysis where ethically appropriate.

## Contributing

Contributions, suggestions, and research discussions are welcome.

1. Fork the repository.
2. Create a new feature branch.
3. Make your changes.
4. Test the implementation.
5. Submit a pull request describing your contribution.

For substantial changes, open an issue first to discuss the proposed approach.

## License

This project is distributed under the license included in the repository.

If no license file is present, the project should be treated as having no explicit open-source license.

## Author

**Ankur Goswami**

Computer Science and Engineering Student  
Interested in Artificial Intelligence, Machine Learning, Human-Computer Interaction, and Healthcare AI.

- GitHub: [@AnkurCraft](https://github.com/AnkurCraft)

---

<p align="center">
  <strong>TypeSense-AI</strong><br>
  <em>Exploring the relationship between typing behaviour and cognitive-state estimation.</em>
</p>
