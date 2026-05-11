# Chronos-LoRA: Department Store Footfall Forecasting

This project implements a multi-variable time-series forecasting system using **Amazon Chronos**, fine-tuned with **LoRA (Low-Rank Adaptation)**. The primary goal is to predict department store footfall based on historical data and environmental features.

## 📁 Project Structure
The project is organized within the `Chronos/` root directory as follows:
Chronos/
├── Chronos Data/
│   ├── training_dataset.csv
│   └── validate_dataset.csv
├── Client_test/
│   ├── run_prediction.bat
│   └── validate_dataset.csv
├── Kaggle Export/
│   └── model_export.zip
└── Chronos(LoRA).py

## 🛠️ Components Description

- **Chronos(LoRA).py**: The main training script designed for the Kaggle environment. It includes data cleaning, feature engineering (integrating factors like holidays and weather), LoRA configuration, and the fine-tuning logic for the `amazon/chronos-t5-base` model.
- **model_export.zip**: A compressed package containing the trained LoRA adapters, custom projection layer weights (`projections.bin`), and the fitted scalers required for data normalization and inverse transformation.
- **run_prediction.bat**: A Windows batch script utilized for client-side testing. It automates the process of extracting the latest 64-day context from a local CSV, converting it to JSON, and calling the deployed FastAPI server for remote inference.

## 📊 Model & Features

### 1. Base Model
We utilize **Amazon Chronos (T5-Base)**, a pre-trained language model specialized in time-series forecasting.

### 2. Multi-Variable Integration
The model is enhanced to process 7 distinct input features:
- **Environmental & Calendar**: `Weekday`, `Is_Holiday`, `Temperature`, `Rainfall`, `Is_Promotion`, `Station_Flow`
- **Traffic & Target**: `Footfall` (Historical count)

### 3. Performance
The fine-tuned model demonstrates strong predictive capabilities on the validation set, capturing trends with acceptable error metrics (MAE/RMSE).

## 💻 Workflow
1. **Training**: Execute `Chronos(LoRA).py` on Kaggle (GPU) to fine-tune the model.
2. **Export**: Download `model_export.zip` and move it to your deployment environment.
3. **Deployment**: Host the model via FastAPI (using `nest_asyncio` and `ngrok` for external access if needed).
4. **Testing**: Run `run_prediction.bat` from your local machine to send data to the API and receive the next 7-day forecast.

## ⚙️ Technical Requirements
- **Platform**: Kaggle (Training), WSL2/Linux/Windows (Deployment)
- **Language**: Python 3.x
- **Key Libraries**: `chronos-forecasting`, `peft` (for LoRA), `transformers`, `fastapi`, `torch`, `scikit-learn`
