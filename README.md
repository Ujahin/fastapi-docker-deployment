# Heart Disease Prediction API

A machine learning-powered REST API that predicts heart disease classification based on 13 health-related input features. The project uses Scikit-learn for model development, FastAPI for backend API development, and Docker for containerization and deployment.

## Project Overview

The objective of this project is to demonstrate how machine learning models can be integrated into a backend application and made accessible through REST APIs.

We trained a Random Forest classification model using a publicly available heart disease dataset, evaluated its performance, and developed a FastAPI application that allows users and other applications to obtain predictions without running the machine learning model manually.

The application is containerized using Docker and configured for cloud deployment on Render.

> **Disclaimer:** This project is developed for educational and demonstration purposes only. It is not a medical device and must not be used for medical diagnosis or treatment decisions.

<img width="539" height="439" alt="image" src="https://github.com/user-attachments/assets/2433aadc-7196-4f76-b032-5c2ba1b44bb0" />


## Key Features

- Machine learning-based heart disease classification
- Prediction using 13 input features
- Pre-trained Random Forest model
- REST API developed using FastAPI
- Automatic input validation using Pydantic
- Prediction probability for the positive class
- Interactive API documentation using Swagger UI
- Model information and health-check endpoints
- Docker containerization
- Cloud deployment support

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and evaluation |
| Random Forest | Classification algorithm |
| Joblib | Model serialization and loading |
| FastAPI | REST API development |
| Pydantic | Input validation |
| Uvicorn | ASGI server |
| Docker | Application containerization |
| Render | Cloud deployment platform |

## Dataset

The project uses the publicly available Heart Disease Dataset from Kaggle.

Dataset source:
https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset

### Dataset Overview

| Property | Value |
|---|---|
| Original records | 1,025 |
| Unique records after removing duplicates | 302 |
| Input features | 13 |
| Target variable | Heart disease classification |
| Training records | 241 |
| Testing records | 61 |
| Train-test split | 80:20 |

### Input Features

| Feature | Description |
|---|---|
| age | Age in years |
| sex | Encoded biological sex |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar indicator |
| restecg | Resting electrocardiographic results |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | Exercise-induced ST depression |
| slope | Slope of the peak exercise ST segment |
| ca | Encoded number of major vessels |
| thal | Encoded thalassemia-related feature |

## Machine Learning Workflow

The following steps were performed to develop the prediction model:

1. Collected the heart disease dataset from Kaggle.
2. Loaded the dataset using Pandas.
3. Removed duplicate records to reduce data leakage.
4. Separated the input features and target variable.
5. Divided the dataset into training and testing sets.
6. Applied StandardScaler as part of the preprocessing pipeline.
7. Trained a Random Forest Classifier with 200 decision trees.
8. Evaluated the model using the held-out test dataset.
9. Saved the trained model using Joblib.
10. Integrated the saved model into a FastAPI application.

### System Architecture

```mermaid
flowchart TD
    A[Heart Disease Dataset] --> B[Data Preprocessing]
    B --> C[Model Training]
    C --> D[Model Evaluation]
    D --> E[Saved ML Model]
    E --> F[FastAPI Backend]
    G[Client Request] --> H[Input Validation]
    H --> F
    F --> I[Prediction Response]
```

## Model Performance

| Metric | Result |
|---|---|
| Algorithm | Random Forest Classifier |
| Number of decision trees | 200 |
| Test accuracy | 75.41% |
| Macro-average precision | 0.75 |
| Macro-average recall | 0.75 |
| Macro-average F1-score | 0.75 |
| Test dataset size | 61 records |

The model correctly classified 46 out of 61 test records.

Although the model demonstrates the feasibility of integrating machine learning into a REST API, its accuracy and limited dataset size make it unsuitable for clinical use.

## Project Structure

```text
heart-disease-api/
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── data/
│   └── heart.csv
├── model/
│   └── heart_model.joblib
├── train.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
└── README.md
```

### Main Components

- `app/main.py` — FastAPI application and API endpoints.
- `app/schemas.py` — Request and response schemas with input validation.
- `train.py` — Data preprocessing, model training, and evaluation.
- `model/heart_model.joblib` — Pre-trained machine learning model.
- `data/heart.csv` — Heart disease dataset.
- `requirements.txt` — Required Python dependencies.
- `Dockerfile` — Docker image configuration.
- `docker-compose.yml` — Container execution configuration.

## Getting Started

### Prerequisites

- Python 3.11
- pip
- Git (optional)
- Docker Desktop (optional)
- VS Code or another code editor

### 1. Download the Project

Clone the GitHub repository or download and extract the ZIP file.

Open the project root directory in VS Code.

### 2. Create a Virtual Environment

For Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Application

```bash
python -m uvicorn app.main:app --reload
```

The API will be available at:

```text
http://localhost:8000
```

Open the interactive Swagger UI:

http://localhost:8000/docs

No database, API key, or environment file is required for local execution.

## API Documentation

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks whether the API and model are available |
| GET | `/info` | Returns model information and input features |
| POST | `/predict` | Generates a heart disease classification |
| GET | `/docs` | Opens interactive Swagger API documentation |
| GET | `/redoc` | Opens ReDoc API documentation |

## How to Make a Prediction

Open Swagger UI at:

http://localhost:8000/docs

1. Expand the `POST /predict` endpoint.
2. Click **Try it out**.
3. Enter the following example JSON.
4. Click **Execute**.

### Example Request

```json
{
  "age": 58,
  "sex": 1,
  "cp": 0,
  "trestbps": 140,
  "chol": 240,
  "fbs": 0,
  "restecg": 1,
  "thalach": 120,
  "exang": 1,
  "oldpeak": 2.0,
  "slope": 1,
  "ca": 2,
  "thal": 3
}
```

### Example Response

```json
{
  "heart_disease": false,
  "probability": 0.005
}
```

### Response Description

- `heart_disease`: Boolean classification generated by the model.
  - `true`: Predicted positive class.
  - `false`: Predicted negative class.
- `probability`: Estimated model probability for the positive class, ranging from 0 to 1.

The probability is a machine learning output, not a clinically validated estimate of an individual's health risk.

## Retraining the Model (Optional)

A trained model is already included in the repository. Users can run the API directly without retraining.

To train a new model:

```bash
python train.py
```

The trained model will be saved at:

```text
model/heart_model.joblib
```

Use Scikit-learn version `1.5.2` to maintain compatibility with the included model and project requirements.

If deploying a retrained model, commit the updated model file to the repository.

## Running with Docker

Make sure Docker Desktop or Docker Engine is installed and running.

Build and start the container:

```bash
docker compose up --build
```

Access Swagger UI at:

http://localhost:8000/docs

To stop the container:

```bash
docker compose down
```

Docker eliminates the need to manually configure the Python environment and install dependencies on the host machine.

## Deploying on Render

1. Push the project to a GitHub repository.
2. Create a new Web Service on Render.
3. Connect the GitHub repository.
4. Select Docker as the deployment environment.
5. Leave the root directory blank if the Dockerfile is at the repository root.
6. Set the health-check path to `/health`.
7. Deploy the application.

The Docker configuration automatically uses the `PORT` environment variable provided by Render.

Once deployed, the API can be accessed remotely through the generated service URL.   

## Live Deployment

The Heart Disease Prediction API is successfully deployed
on Render using Docker.

- [Live API](https://fastapi-docker-deployment-1.onrender.com)
- [Swagger Documentation](https://fastapi-docker-deployment-1.onrender.com/docs)
- [Health Check](https://fastapi-docker-deployment-1.onrender.com/health)
- [Model Information](https://fastapi-docker-deployment-1.onrender.com/info)

## Potential Use Cases

- Machine learning model deployment demonstrations
- Academic and university projects
- Learning REST API development
- Integrating machine learning into web or mobile applications
- Practicing Docker and cloud deployment
- Building educational health-related software prototypes

## Limitations

- The model was trained on a relatively small dataset.
- The model has not been clinically validated.
- Dataset feature encodings must be understood before providing inputs.
- Model probabilities are not calibrated clinical risk estimates.
- The current API does not implement authentication or rate limiting.
- Predictions must not be used as a substitute for professional medical advice.

## Future Improvements

- Train the model using larger and more diverse datasets.
- Compare multiple machine learning algorithms.
- Implement hyperparameter optimization.
- Add model explainability using SHAP.
- Develop a frontend interface for easier interaction.
- Implement API authentication and rate limiting.
- Add automated testing and CI/CD pipelines.

## Conclusion

This project demonstrates an end-to-end machine learning development and deployment workflow, covering data preprocessing, model training, performance evaluation, REST API development, containerization, and cloud deployment.

The final product is a reusable machine learning API that allows developers to integrate model predictions into other applications through HTTP requests.
