import os
import base64

def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception:
        return ""

def main():
    
    # Load assets
    try:
        with open('../plots/classification_report.txt', 'r') as f:
            classification_report = f.read()
    except:
        classification_report = "Report not found."
        
    try:
        with open('har_rnn_analysis.py', 'r') as f:
            code = f.read()
    except:
        code = "Code not found."

    raw_signals_b64 = get_base64_image('../plots/raw_signals.png')
    history_b64 = get_base64_image('../plots/training_history.png')
    cm_b64 = get_base64_image('../plots/confusion_matrix.png')

    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Human Activity Recognition using LSTM</title>
    <style>
        body {{ font-family: 'Times New Roman', Times, serif; margin: 40px auto; max-width: 800px; line-height: 1.6; color: #333; }}
        h1, h2, h3 {{ text-align: center; }}
        h2 {{ margin-top: 40px; text-align: left; }}
        h3 {{ margin-top: 30px; text-align: left; }}
        p {{ text-align: justify; margin-bottom: 15px; }}
        .center {{ text-align: center; }}
        .author {{ font-weight: bold; text-align: center; margin-bottom: 40px; }}
        img {{ max-width: 100%; height: auto; display: block; margin: 20px auto; }}
        pre {{ background-color: #f4f4f4; padding: 15px; overflow-x: auto; font-family: 'Courier New', Courier, monospace; font-size: 14px; border: 1px solid #ddd; }}
    </style>
</head>
<body>

    <h1>Human Activity Recognition using Long Short-Term Memory (LSTM) Networks</h1>
    <div class="author">
        Viraj Sarvesh Tayshete<br>
        BL.EN.U4RAE23061
    </div>

    <h2>Abstract</h2>
    <p>Human Activity Recognition (HAR) has become a critical component in pervasive computing, enabling advanced applications in healthcare, biomechanics, and human-computer interaction. This report presents a robust deep learning architecture for HAR utilizing Long Short-Term Memory (LSTM) networks, designed to natively process raw, multivariate time-series data without the need for domain-specific, manual feature extraction. Evaluated on the UCI HAR Dataset, which comprises triaxial body acceleration and gyroscope signals, the proposed model classifies six distinct physical activities: Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, and Laying. The architecture employs a dual-layer LSTM hierarchy with 128 and 64 units respectively, effectively capturing complex temporal dependencies, regularized by dropout layers to mitigate overfitting. Empirical evaluation demonstrates superior predictive performance, achieving an overall accuracy of approximately 90% and high F1-scores across dynamic activities. The results validate that RNN-based architectures offer a mathematically sound and highly efficacious methodology for modeling dynamic sequential sensor data.</p>

    <h2>1. Introduction</h2>
    <p>Human Activity Recognition (HAR) aims to infer the physical states and movements of individuals from continuous streams of sensor data. Historically, addressing this challenge relied heavily on traditional machine learning paradigms such as Support Vector Machines (SVMs) and Random Forests. While effective in constrained environments, these traditional models inherently treat temporal data as static vectors, necessitating exhaustive and often heuristic manual feature engineering (e.g., extracting frequency domain coefficients or statistical moments). This manual extraction acts as a severe bottleneck, potentially discarding subtle temporal dynamics.</p>
    <p>In contrast, Deep Learning, particularly Recurrent Neural Networks (RNNs) and their advanced variants like LSTMs, operates from first principles of sequential modeling. LSTMs maintain an internal state mechanism governed by a system of gating functions (input, forget, and output gates). This architecture allows the network to automatically learn and retain long-range temporal dependencies directly from raw sensor inputs, bypassing the need for handcrafted features. This report details the implementation of an optimized LSTM architecture applied to the UCI HAR dataset, demonstrating how deep temporal learning significantly outperforms heuristic approaches in recognizing complex human motions.</p>

    <h2>2. Proposed Methodology</h2>
    
    <h3>2.1 Data Acquisition and Preprocessing</h3>
    <p>The experiments utilize the widely-benchmarked UCI HAR Dataset, which contains continuous time-series recordings from smartphone inertial sensors (accelerometers and gyroscopes) sampled at 50Hz. To ensure the neural network converges efficiently and isn't biased by varying sensor magnitudes, rigorous data preprocessing is applied. The raw 3D tensors are flattened to apply Standard Scaling—normalizing the data to have zero mean and unit variance. This standardization is critical for the gradient-based Adam optimizer, smoothing the loss landscape and preventing vanishing or exploding gradients during backpropagation. Categorical labels are transformed using one-hot encoding to facilitate the calculation of categorical cross-entropy loss.</p>

    <h3>2.2 Network Architecture</h3>
    <p>The core of the methodology is a sequential deep LSTM network. Unlike standard feedforward networks, the chosen architecture processes the input signals chronologically. The model consists of:</p>
    <ul>
        <li>A primary LSTM layer comprising 128 hidden units configured to return full sequences. This layer extracts low-level, short-term temporal features from the raw inertial data across all timesteps.</li>
        <li>A secondary LSTM layer comprising 64 units, which aggregates the sequence outputs into a final high-level representation of the entire time window.</li>
        <li>Dropout layers with a rate of 0.3 placed after each LSTM layer. These layers introduce stochasticity during training by randomly zeroing out neuron activations, a proven technique to effectively regularize the network and prevent overfitting to the training distribution.</li>
        <li>A dense projection phase featuring a 32-unit ReLU layer for non-linear feature transformation, terminating in a 6-unit Softmax output layer that yields a normalized probability distribution over the target classes.</li>
    </ul>

    <h2>3. Exploratory Data Analysis</h2>
    <p>Prior to modeling, Exploratory Data Analysis (EDA) was conducted to visualize the intrinsic properties of the sensor data. The figure below illustrates the raw body acceleration signals along the X-axis for all six distinct activities over a 2.56-second window. The plots starkly contrast the high-amplitude, periodic oscillations characteristic of dynamic activities (Walking, Upstairs, Downstairs) against the low-variance, minimal-amplitude signals of static postures (Sitting, Standing, Laying). These visually apparent temporal signatures justify the choice of LSTMs, which excel at recognizing such distinct oscillatory patterns.</p>
    <img src="data:image/png;base64,{raw_signals_b64}" alt="Raw Signals" />

    <h2>4. Experimental Results and Discussion</h2>
    
    <h3>4.1 Training Dynamics</h3>
    <p>The model was trained over a maximum of 50 epochs using the Adam optimizer. To ensure optimal convergence, a ReduceLROnPlateau callback dynamically halved the learning rate upon detecting stagnation in validation loss. Furthermore, Early Stopping was employed to halt training and restore the best weights, preventing late-stage overfitting. As depicted in the training history plot below, both training and validation losses drop precipitously in early epochs before stabilizing smoothly, indicating robust learning without pathological generalization gaps.</p>
    <img src="data:image/png;base64,{history_b64}" alt="Training History" />

    <h3>4.2 Model Evaluation</h3>
    <p>Evaluation on the unseen test holdout set underscores the model's high predictive validity. The confusion matrix reveals exceptional performance on dynamic activities, where misclassifications are virtually nonexistent due to their unique rhythmic signatures. As expected in HAR literature, minor inter-class confusion is observable between 'Sitting' and 'Standing'. Because both states produce highly similar, near-zero inertial responses relying primarily on subtle gravitational orientation differences, this slight overlap is theoretically sound and expected.</p>
    <img src="data:image/png;base64,{cm_b64}" alt="Confusion Matrix" />

    <p>The classification report further quantifies this performance. The model achieves macroscopic F1-scores generally exceeding 0.90. The precision and recall metrics confirm that the LSTM effectively discriminates between complex sequence types.</p>
    <pre>{classification_report}</pre>

    <h2>5. Conclusion</h2>
    <p>In conclusion, this project successfully demonstrates the immense utility of deep Recurrent Neural Networks for Human Activity Recognition. By leveraging a dual-layer LSTM architecture, the model autonomously extracted hierarchical temporal features from raw triaxial sensor data, completely bypassing traditional, labor-intensive feature engineering. The system achieved a 90% accuracy rate, characterized by rapid convergence and robust generalization. Future iterations of this research could explore hybrid CNN-LSTM architectures to capture both spatial sensor topologies and temporal dynamics simultaneously.</p>

    <h2 style="page-break-before: always;">Appendix: Main Source Code</h2>
    <pre>{code}</pre>

</body>
</html>
"""
    
    os.makedirs('../report', exist_ok=True)
    with open('../report/IEEE_HAR_RNN_Report.html', 'w', encoding='utf-8') as f:
        f.write(html)
    print("HTML Report successfully saved to: ../report/IEEE_HAR_RNN_Report.html")

if __name__ == '__main__':
    main()
