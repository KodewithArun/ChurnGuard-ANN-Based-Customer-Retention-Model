# ChurnGuard: ANN-Based Customer Retention Model

![System UI](SystemUI.png)

## Table of Contents
- [Description](#description)
- [Features](#features)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Setup Instructions](#setup-instructions)
- [Usage](#usage)
- [Model Training and Evaluation](#model-training-and-evaluation)
- [Contributing](#contributing)
- [License](#license)

## Description
ChurnGuard is an Artificial Neural Network (ANN)-based customer retention model designed to predict customer churn for businesses. By leveraging various customer demographic and behavioral data, this system helps identify customers at high risk of churning, enabling proactive intervention and targeted retention strategies. The project includes a comprehensive data preprocessing pipeline, an ANN model built with TensorFlow/Keras, and an interactive web application built with Streamlit for real-time churn prediction.

## Features
- **Data Preprocessing:** Robust handling of categorical features using One-Hot Encoding and numerical feature scaling with StandardScaler.
- **Advanced ANN Model:** An Artificial Neural Network (ANN) built using TensorFlow and Keras for accurate churn prediction.
- **Hyperparameter Optimization:** Utilizes `GridSearchCV` and `KerasClassifier` to fine-tune model hyperparameters, ensuring optimal performance.
- **Model Persistence:** The trained ANN model, `StandardScaler`, and `OneHotEncoder` are saved and loaded using `pickle` for efficient reuse and deployment.
- **Interactive Web Application:** A user-friendly interface developed with Streamlit for real-time customer churn prediction. The application allows users to input various customer details and provides immediate churn probability and classification.
- **Pre-set Scenarios:** Includes "High Risk" and "Low Risk" dummy data presets in the Streamlit application for quick demonstration and testing.
- **Comprehensive Experimentation:** A Jupyter Notebook (`experimentann.ipynb`) details the entire model development lifecycle, from data loading and preprocessing to model training, evaluation, and hyperparameter tuning.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow
- Keras
- Streamlit
- Matplotlib
- Seaborn
- TensorBoard
- Scikeras
- Jupyter Notebook

## Project Structure
```
.
├── app.py                      # Streamlit web application for churn prediction
├── data/                       # Directory for dataset
│   └── Churn_Modelling.csv     # Raw customer churn data
├── model/                      # Directory for trained models and preprocessors
│   ├── churn_model.h5          # Trained Keras ANN model
│   ├── encoder.pkl             # Trained OneHotEncoder for categorical features
│   └── scaler.pkl              # Trained StandardScaler for numerical features
├── notebook/                   # Directory for Jupyter notebooks
│   ├── experimentann.ipynb     # Detailed notebook for model development, training, and evaluation
│   └── logs/                   # TensorBoard logs for model training
├── README.md                   # Project documentation
├── requirements.txt            # Python dependencies
└── SystemUI.png                # Screenshot of the Streamlit application UI
```

## Setup Instructions

To get a copy of this project up and running on your local machine, follow these steps:

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/KodewithArun/ChurnGuard-ANN-Based-Customer-Retention-Model.git
    cd ChurnGuard-ANN-Based-Customer-Retention-Model
    ```

2.  **Create a Virtual Environment (Recommended):**
    ```bash
    python -m venv venv
    ```

3.  **Activate the Virtual Environment:**
    -   **Windows:**
        ```bash
        .\venv\Scripts\activate
        ```
    -   **macOS/Linux:**
        ```bash
        source venv/bin/activate
        ```

4.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Running the Streamlit Web Application

To launch the interactive churn prediction application:

```bash
streamlit run app.py
```

The application will open in your web browser, where you can input customer details and get real-time churn predictions.

### Running the Jupyter Notebook for Experimentation

To explore the model development process, training, and evaluation in detail:

1.  **Start Jupyter Notebook:**
    ```bash
    jupyter notebook
    ```
2.  Open `notebook/experimentann.ipynb` in your browser.

### Viewing TensorBoard Logs

During model training, TensorBoard logs are generated to visualize the training process:

1.  **Navigate to the project root directory.**
2.  **Launch TensorBoard:**
    ```bash
    tensorboard --logdir notebook/logs/fit
    ```
    Open the provided URL in your browser to view training metrics and graphs.

## Model Training and Evaluation

The `notebook/experimentann.ipynb` file contains the complete workflow for training and evaluating the ANN model:

-   **Data Loading and Preprocessing:** Steps for loading `Churn_Modelling.csv`, handling missing values (if any), encoding categorical features (`Geography`, `Gender`), and scaling numerical features.
-   **ANN Model Architecture:** Details on the sequential model, dense layers, activation functions (`relu`, `sigmoid`), and input shape.
-   **Compilation and Training:** Usage of `Adam` optimizer, `BinaryCrossentropy` loss, and `accuracy` metric. Implementation of `EarlyStopping` and `TensorBoard` callbacks to monitor and optimize training.
-   **Hyperparameter Tuning:** Example of `GridSearchCV` with `KerasClassifier` to find the best combination of neurons, layers, and epochs for the ANN.
-   **Model Saving and Loading:** Demonstrates how to save and load the trained Keras model and preprocessors using `pickle`.

## Contributing
Contributions are welcome! If you'd like to improve this project, please follow these steps:

1.  Fork the repository.
2.  Create a new branch: `git checkout -b feature/your-feature-name`
3.  Make your changes and commit them: `git commit -m 'Add your feature'`
4.  Push to the branch: `git push origin feature/your-feature-name`
5.  Open a Pull Request.

## License
This project is licensed under the MIT License - see the LICENSE file for details.
