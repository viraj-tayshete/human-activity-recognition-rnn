# Human Activity Recognition using Long Short-Term Memory (LSTM) Networks

An advanced academic project focusing on sequential deep learning for Human Activity Recognition (HAR) using triaxial accelerometer and gyroscope data.

---

## 👥 Author Information
* **Name:** Viraj Sarvesh Tayshete
* **Student ID:** BL.EN.U4RAE23061
* **Course/Affiliation:** Robotics and Autonomous Systems / Recurrent Neural Networks (RNN)

---

## 📝 Abstract
Human Activity Recognition (HAR) is a key pillar of pervasive computing and modern biomechanics. Historically, classification of activities from inertial signals relied on heuristic, hand-crafted features. This project develops a deep learning pipeline utilizing **Long Short-Term Memory (LSTM)** recurrent neural networks to natively ingest, process, and classify continuous triaxial inertial signals from smartphones. 

Evaluated on the benchmark **UCI HAR Dataset** (comprising 3-axial acceleration and 3-axial angular velocity from a smartphone mounted on the waist), our model accurately classifies six distinct physical activities: **Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, and Laying**. The proposed dual-layer LSTM network achieves an overall accuracy of **~90%**, regularized with dropout layers to guarantee generalization across unseen users.

---

## 📈 Architecture & Workflow

The deep learning pipeline is structured as follows:

```mermaid
graph TD
    A[Raw Inertial Signals <br/> 3-axial Accel + 3-axial Gyro] --> B[Standard Scaling <br/> Standardization]
    B --> C[Sliding Window 3D Tensors <br/> 128 Timesteps x 6 Channels]
    C --> D[LSTM Layer 1 <br/> 128 Hidden Units / Sequence Output]
    D --> E[Dropout Regularization <br/> Rate = 0.3]
    E --> F[LSTM Layer 2 <br/> 64 Hidden Units / Vector Output]
    F --> G[Dropout Regularization <br/> Rate = 0.3]
    G --> H[Dense Layer <br/> 32 Units + ReLU]
    H --> I[Softmax Projection <br/> 6-class Probability Distribution]
    I --> J[Activity Prediction]
```

---

## 📊 Experimental Results

### 1. Raw Signal Exploration
Sensor signals show distinct amplitudes and periodicities. Dynamic activities (walking, upstairs, downstairs) exhibit high-frequency rhythmic oscillations, whereas static states (sitting, standing, laying) are near-zero variance lines.

![Raw Signals](plots/raw_signals.png)

### 2. Training Dynamics
The loss curves stabilize smoothly, demonstrating high-performance convergence through standard scaling, learning rate decay (`ReduceLROnPlateau`), and early stopping to prevent late-stage overfitting.

![Training History](plots/training_history.png)

### 3. Classification Performance
The model exhibits exceptional precision and recall for dynamic activities. As expected, minor inter-class overlap is observed between static activities like "Sitting" and "Standing" due to highly identical gravity alignment.

![Confusion Matrix](plots/confusion_matrix.png)

---

## 📂 Project Structure

```bash
.
├── README.md                          # Project Documentation
├── .gitignore                         # Git exclusion rules
├── data/
│   └── UCI HAR Dataset.names          # Dataset documentation
├── models/
│   └── best_lstm_model.keras          # Saved Tensorflow model (ignored in Git)
├── notebooks/
│   ├── har_rnn_analysis.py            # Core ML training pipeline
│   ├── generate_report.py             # Word document generator
│   └── generate_html_report.py        # HTML document generator
├── plots/
│   ├── raw_signals.png                # EDA Plot
│   ├── training_history.png           # Training Curves
│   ├── confusion_matrix.png           # Confusion Matrix
│   └── classification_report.txt      # Precision/Recall Metrics
└── report/
    ├── IEEE_HAR_RNN_Report.docx       # IEEE-Style Microsoft Word Report
    └── IEEE_HAR_RNN_Report.html       # Web-viewable HTML version
```

---

## 🚀 Setup & Execution

### 1. Clone & Set Up Environment
```bash
# Clone the repository
git clone https://github.com/viraj-tayshete/human-activity-recognition-rnn.git
cd human-activity-recognition-rnn

# Set up virtual environment
python3 -m venv notebooks/venv
source notebooks/venv/bin/activate

# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow python-docx
```

### 2. Download UCI HAR Dataset
The training script expects raw data placed in `data/UCI HAR Dataset/`. Download the dataset from [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones) and unpack it to match the structure.

### 3. Execute Analysis & Generate Reports
```bash
# Run the training, evaluation, and EDA pipeline
python notebooks/har_rnn_analysis.py

# Generate the academic IEEE report
python notebooks/generate_report.py
python notebooks/generate_html_report.py
```

---

## 📑 Report Formats Available
* **Word Document (docx):** Highly polished, standard IEEE two-column styling at [report/IEEE_HAR_RNN_Report.docx](report/IEEE_HAR_RNN_Report.docx).
* **HTML Version:** Formatted nicely with embedded figures, readable on any browser at [report/IEEE_HAR_RNN_Report.html](report/IEEE_HAR_RNN_Report.html).
