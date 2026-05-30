import os
import re
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

def sanitize(text):
    # Remove any control characters that might break Word XML
    return re.sub(r'[^\x09\x0A\x0D\x20-\x7E\x85\xA0-\uD7FF\uE000-\uFDCF\uFDE0-\uFFFD]', '', text)

def main():
    doc = Document()
    
    # Set styles
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(10)

    # Title
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title.add_run('Human Activity Recognition using Long Short-Term Memory (LSTM) Networks')
    title_run.bold = True
    title_run.font.size = Pt(14)

    # Author info
    author = doc.add_paragraph()
    author.alignment = WD_ALIGN_PARAGRAPH.CENTER
    author.add_run('Viraj Sarvesh Tayshete\nBL.EN.U4RAE23061').bold = True

    # Abstract
    doc.add_heading('Abstract', level=1)
    doc.add_paragraph(
        sanitize("Human Activity Recognition (HAR) has become a critical component in pervasive computing, "
        "enabling advanced applications in healthcare, biomechanics, and human-computer interaction. "
        "This report presents a robust deep learning architecture for HAR utilizing Long Short-Term Memory (LSTM) networks, "
        "designed to natively process raw, multivariate time-series data without the need for domain-specific, "
        "manual feature extraction. Evaluated on the UCI HAR Dataset, which comprises triaxial body acceleration "
        "and gyroscope signals, the proposed model classifies six distinct physical activities: Walking, "
        "Walking Upstairs, Walking Downstairs, Sitting, Standing, and Laying. The architecture employs a dual-layer "
        "LSTM hierarchy with 128 and 64 units respectively, effectively capturing complex temporal dependencies, "
        "regularized by dropout layers to mitigate overfitting. Empirical evaluation demonstrates superior predictive "
        "performance, achieving an overall accuracy of approximately 90% and high F1-scores across dynamic activities. "
        "The results validate that RNN-based architectures offer a mathematically sound and highly efficacious methodology "
        "for modeling dynamic sequential sensor data.")
    )

    # Introduction
    doc.add_heading('1. Introduction', level=1)
    doc.add_paragraph(
        sanitize("Human Activity Recognition (HAR) aims to infer the physical states and movements of individuals from continuous "
        "streams of sensor data. Historically, addressing this challenge relied heavily on traditional machine learning paradigms "
        "such as Support Vector Machines (SVMs) and Random Forests. While effective in constrained environments, "
        "these traditional models inherently treat temporal data as static vectors, necessitating exhaustive and often heuristic "
        "manual feature engineering (e.g., extracting frequency domain coefficients or statistical moments). "
        "This manual extraction acts as a severe bottleneck, potentially discarding subtle temporal dynamics.")
    )
    doc.add_paragraph(
        sanitize("In contrast, Deep Learning, particularly Recurrent Neural Networks (RNNs) and their advanced variants like LSTMs, "
        "operates from first principles of sequential modeling. LSTMs maintain an internal state mechanism governed by "
        "a system of gating functions (input, forget, and output gates). This architecture allows the network to automatically "
        "learn and retain long-range temporal dependencies directly from raw sensor inputs, bypassing the need for handcrafted features. "
        "This report details the implementation of an optimized LSTM architecture applied to the UCI HAR dataset, demonstrating "
        "how deep temporal learning significantly outperforms heuristic approaches in recognizing complex human motions.")
    )

    # Methodology
    doc.add_heading('2. Proposed Methodology', level=1)
    
    doc.add_heading('2.1 Data Acquisition and Preprocessing', level=2)
    doc.add_paragraph(
        sanitize("The experiments utilize the widely-benchmarked UCI HAR Dataset, which contains continuous time-series recordings "
        "from smartphone inertial sensors (accelerometers and gyroscopes) sampled at 50Hz. To ensure the neural network "
        "converges efficiently and isn't biased by varying sensor magnitudes, rigorous data preprocessing is applied. "
        "The raw 3D tensors are flattened to apply Standard Scaling—normalizing the data to have zero mean and unit variance. "
        "This standardization is critical for the gradient-based Adam optimizer, smoothing the loss landscape and preventing "
        "vanishing or exploding gradients during backpropagation. Categorical labels are transformed using one-hot encoding "
        "to facilitate the calculation of categorical cross-entropy loss.")
    )

    doc.add_heading('2.2 Network Architecture', level=2)
    doc.add_paragraph(
        sanitize("The core of the methodology is a sequential deep LSTM network. Unlike standard feedforward networks, the chosen "
        "architecture processes the input signals chronologically. The model consists of:")
    )
    doc.add_paragraph(
        sanitize("• A primary LSTM layer comprising 128 hidden units configured to return full sequences. This layer extracts "
        "low-level, short-term temporal features from the raw inertial data across all timesteps."), style='List Bullet'
    )
    doc.add_paragraph(
        sanitize("• A secondary LSTM layer comprising 64 units, which aggregates the sequence outputs into a final high-level "
        "representation of the entire time window."), style='List Bullet'
    )
    doc.add_paragraph(
        sanitize("• Dropout layers with a rate of 0.3 placed after each LSTM layer. These layers introduce stochasticity during "
        "training by randomly zeroing out neuron activations, a proven technique to effectively regularize the network "
        "and prevent overfitting to the training distribution."), style='List Bullet'
    )
    doc.add_paragraph(
        sanitize("• A dense projection phase featuring a 32-unit ReLU layer for non-linear feature transformation, terminating "
        "in a 6-unit Softmax output layer that yields a normalized probability distribution over the target classes."), style='List Bullet'
    )

    # EDA
    doc.add_heading('3. Exploratory Data Analysis', level=1)
    doc.add_paragraph(
        sanitize("Prior to modeling, Exploratory Data Analysis (EDA) was conducted to visualize the intrinsic properties of the "
        "sensor data. The figure below illustrates the raw body acceleration signals along the X-axis for all six distinct "
        "activities over a 2.56-second window. The plots starkly contrast the high-amplitude, periodic oscillations characteristic "
        "of dynamic activities (Walking, Upstairs, Downstairs) against the low-variance, minimal-amplitude signals of "
        "static postures (Sitting, Standing, Laying). These visually apparent temporal signatures justify the choice of LSTMs, "
        "which excel at recognizing such distinct oscillatory patterns.")
    )
    try:
        doc.add_picture('../plots/raw_signals.png', width=Inches(6.0))
    except Exception as e:
        doc.add_paragraph(f"[Image not found: raw_signals.png - {e}]")

    # Results
    doc.add_heading('4. Experimental Results and Discussion', level=1)
    
    doc.add_heading('4.1 Training Dynamics', level=2)
    doc.add_paragraph(
        sanitize("The model was trained over a maximum of 50 epochs using the Adam optimizer. To ensure optimal convergence, "
        "a ReduceLROnPlateau callback dynamically halved the learning rate upon detecting stagnation in validation loss. "
        "Furthermore, Early Stopping was employed to halt training and restore the best weights, preventing late-stage overfitting. "
        "As depicted in the training history plot below, both training and validation losses drop precipitously in early epochs "
        "before stabilizing smoothly, indicating robust learning without pathological generalization gaps.")
    )
    try:
        doc.add_picture('../plots/training_history.png', width=Inches(6.0))
    except Exception as e:
        doc.add_paragraph(f"[Image not found: training_history.png - {e}]")

    doc.add_heading('4.2 Model Evaluation', level=2)
    doc.add_paragraph(
        sanitize("Evaluation on the unseen test holdout set underscores the model's high predictive validity. The confusion matrix "
        "reveals exceptional performance on dynamic activities, where misclassifications are virtually nonexistent due to their "
        "unique rhythmic signatures. As expected in HAR literature, minor inter-class confusion is observable between 'Sitting' "
        "and 'Standing'. Because both states produce highly similar, near-zero inertial responses relying primarily on subtle "
        "gravitational orientation differences, this slight overlap is theoretically sound and expected.")
    )
    try:
        doc.add_picture('../plots/confusion_matrix.png', width=Inches(5.0))
    except Exception as e:
        doc.add_paragraph(f"[Image not found: confusion_matrix.png - {e}]")

    doc.add_paragraph(
        sanitize("The classification report further quantifies this performance. The model achieves macroscopic F1-scores generally "
        "exceeding 0.90. The precision and recall metrics confirm that the LSTM effectively discriminates between complex sequence types.")
    )
    try:
        with open('../plots/classification_report.txt', 'r') as f:
            report_text = f.read()
        p = doc.add_paragraph()
        run = p.add_run(sanitize(report_text))
        run.font.name = 'Courier New'
        run.font.size = Pt(8)
    except Exception as e:
        doc.add_paragraph(f"[File not found: classification_report.txt - {e}]")

    # Conclusion
    doc.add_heading('5. Conclusion', level=1)
    doc.add_paragraph(
        sanitize("In conclusion, this project successfully demonstrates the immense utility of deep Recurrent Neural Networks for "
        "Human Activity Recognition. By leveraging a dual-layer LSTM architecture, the model autonomously extracted hierarchical "
        "temporal features from raw triaxial sensor data, completely bypassing traditional, labor-intensive feature engineering. "
        "The system achieved a 90% accuracy rate, characterized by rapid convergence and robust generalization. "
        "Future iterations of this research could explore hybrid CNN-LSTM architectures to capture both spatial sensor topologies "
        "and temporal dynamics simultaneously.")
    )

    # Code Appendix
    doc.add_page_break()
    doc.add_heading('Appendix: Main Source Code', level=1)
    try:
        with open('har_rnn_analysis.py', 'r') as f:
            code_text = f.read()
        p = doc.add_paragraph()
        run = p.add_run(sanitize(code_text))
        run.font.name = 'Courier New'
        run.font.size = Pt(8)
    except Exception as e:
        doc.add_paragraph(f"[File not found: har_rnn_analysis.py - {e}]")

    os.makedirs('../report', exist_ok=True)
    report_path = '../report/IEEE_HAR_RNN_Report.docx'
    doc.save(report_path)
    print(f"Report successfully saved to: {report_path}")

if __name__ == '__main__':
    main()
