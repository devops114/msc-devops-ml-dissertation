

# MSc Dissertation: AI/ML Integration in DevOps Automation

This repository contains the code and artefacts for my MSc dissertation on integrating LSTM-based anomaly detection into Azure DevOps and AWS CodePipeline.

## 📁 Project Structure
├── preprocess_logs.py # Script to convert log text to numerical sequences
├── train_model.py # Script to train the LSTM model
├── lstm_model.h5 # Trained LSTM model (output of training)
├── devops_synthetic.log # Sample synthetic log data for training
├── requirements.txt # Python dependencies
└── .gitignore # Files to exclude from version control




## 🚀 How to Reproduce the Results

1.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Preprocess the training data:**
    ```bash
    python preprocess_logs.py
    # Output: preprocessed_data.npy, labels.npy
    ```

3.  **Train the LSTM model:**
    ```bash
    python train_model.py
    # Output: lstm_model.h5
    # Final validation accuracy: **XX.XX%**  <-- ADD YOUR ACCURACY HERE
    ```

## 📊 Results

The LSTM model was successfully trained on synthetic DevOps logs, achieving a validation accuracy of **XX.XX%** in classifying "ERROR" logs.

## ➡️ Next Steps

Integration of the trained model (`lstm_model.h5`) into an AWS Lambda function for real-time log analysis within a CI/CD pipeline.

## 👨‍💻 Author

Zahid Ali Khan
