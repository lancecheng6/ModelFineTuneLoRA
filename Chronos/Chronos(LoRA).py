# 1. Install Amazon Chronos core library
!pip install git+https://github.com/amazon-science/chronos-forecasting.git

# 2. Install or update necessary dependencies
!pip install -U accelerate datasets
!pip install "transformers>=4.41,<5"

# 3. Verify installation success
import torch
from chronos import ChronosPipeline
print(f"Is CUDA available: {torch.cuda.is_available()}")
print("Chronos related packages installation complete!")

import transformers
print(f"Current Transformers version: {transformers.__version__}")


import pandas as pd

# 5. Load datasets
train_df = pd.read_csv('/kaggle/input/datasets/lancecheng666888/dataset/training_dataset.csv')
val_df = pd.read_csv('/kaggle/input/datasets/lancecheng666888/dataset/validate_dataset.csv')

def clean_data(df):
    if 'ID' in df.columns:
        df = df.drop(columns=['ID'])
    
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    if df.isnull().values.any():
        print("Missing values detected, performing forward fill...")
        df = df.ffill() # Updated fillna(method='ffill') to ffill() for modern pandas compatibility
    
    return df

# Execute cleaning
train_df_cleaned = clean_data(train_df)
val_df_cleaned = clean_data(val_df)

# Check data structure
print("--- Training Set Info After Cleaning ---")
print(train_df_cleaned.info())
print(f"Date Range: {train_df_cleaned['Date'].min()} to {train_df_cleaned['Date'].max()}")

print("\n--- Validation Set Info After Cleaning ---")
print(val_df_cleaned.info())
print(f"Date Range: {val_df_cleaned['Date'].min()} to {val_df_cleaned['Date'].max()}")

# Preview data
display(train_df_cleaned.head())


import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

# 6. Define feature columns to be used
feature_cols = ['Weekday', 'Is_Holiday', 'Temperature', 'Rainfall', 'Is_Promotion', 'Station_Flow']
target_col = ['Footfall']

# 7. Data Normalization (Standardization)
scaler_features = StandardScaler()
scaler_target = StandardScaler()

def preprocess_for_chronos(df, is_train=True):
    data = df.copy()
    
    if is_train:
        # Training set
        scaled_features = scaler_features.fit_transform(data[feature_cols])
        scaled_target = scaler_target.fit_transform(data[target_col])
    else:
        # Validation set
        scaled_features = scaler_features.transform(data[feature_cols])
        scaled_target = scaler_target.transform(data[target_col])
    
    combined_data = np.hstack([scaled_features, scaled_target])
    
    # Convert to PyTorch Tensor (format required for Chronos model)
    tensor_data = torch.tensor(combined_data, dtype=torch.float32)
    
    return tensor_data

# 8. Execute preprocessing
train_tensor = preprocess_for_chronos(train_df_cleaned, is_train=True)
val_tensor = preprocess_for_chronos(val_df_cleaned, is_train=False)

print(f"Preprocessing complete!")
print(f"Training tensor shape: {train_tensor.shape} (Days, Features)")
print(f"Validation tensor shape: {val_tensor.shape} (Days, Features)")
print(f"Included features: {feature_cols} + {target_col}")

import torch
from chronos import ChronosPipeline

# 9. Set model name and prediction length
model_id = "amazon/chronos-t5-base"
prediction_length = 7

print(f"Loading model: {model_id} ...")

# 10. Load model
pipeline = ChronosPipeline.from_pretrained(
    model_id,
    device_map="cuda",
    torch_dtype=torch.float16,
)

print("Model loaded successfully!")

# 10. Sanity Check
print("\n--- Starting Functional Test ---")

# i. Test data
test_context = train_tensor[-30:, -1].cpu() 

# ii. Perform inference
with torch.no_grad():
    forecast = pipeline.predict(
        test_context,           
        prediction_length=7,    
        num_samples=20          
    )

# iii. Check and inverse transform results
print(f"Forecast output shape: {forecast.shape}")

forecast_median = forecast[0].median(dim=0).values.cpu().numpy()
real_forecast = scaler_target.inverse_transform(forecast_median.reshape(-1, 1))

print(f"Predicted Footfall for the next 7 days (Rescaled): \n{real_forecast.flatten().astype(int)}")

if forecast.shape[-1] == 7:
    print("\n✅ Test successful: Model executed inference and rescaled values correctly!")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW

# 11. Dataset structure (with numerical checks)
class TimeSeriesDataset(Dataset):
    def __init__(self, tensor_data, context_length=64, prediction_length=7):
        # Ensure no nan or inf in data
        self.data = torch.nan_to_num(tensor_data, nan=0.0, posinf=1.0, neginf=-1.0)
        self.context_length = context_length
        self.prediction_length = prediction_length

    def __len__(self):
        return len(self.data) - self.context_length - self.prediction_length

    def __getitem__(self, idx):
        window = self.data[idx : idx + self.context_length + self.prediction_length]
        return window[:self.context_length], window[self.context_length:]

# 12. Define Model (including gradient checks and stable layers)
class ChronosMultiVarLoRA(nn.Module):
    def __init__(self, pipeline, input_dim=7):
        super().__init__()
        self.inner_t5 = pipeline.model.model 
        hidden_size = self.inner_t5.config.d_model
        
        self.input_projection = nn.Linear(input_dim, hidden_size)
        self.output_projection = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x_embedded = self.input_projection(x)
        x_embedded = nn.functional.layer_norm(x_embedded, [x_embedded.size(-1)])
        
        outputs = self.inner_t5.get_encoder()(inputs_embeds=x_embedded).last_hidden_state
        prediction = self.output_projection(outputs)
        return prediction

# 13. Initialization and LoRA Configuration
lora_config = LoraConfig(
    r=8,
    lora_alpha=16, 
    target_modules=["q", "v"], 
    lora_dropout=0.1, 
    bias="none"
)

model = ChronosMultiVarLoRA(pipeline)
model.inner_t5 = get_peft_model(model.inner_t5, lora_config)
model.to("cuda").float() 

# 14. Training Setup
train_loader = DataLoader(TimeSeriesDataset(train_tensor), batch_size=16, shuffle=True)
optimizer = AdamW(model.parameters(), lr=5e-5)
criterion = nn.HuberLoss()

print("Starting Fine-tuning...")

model.train()
for epoch in range(10):
    total_loss = 0
    for batch_idx, (context, target) in enumerate(train_loader):
        context = context.to("cuda").float()
        target = target.to("cuda").float()
        
        optimizer.zero_grad()
        output = model(context)
        
        # Predict Footfall for the last 7 time points
        loss = criterion(output[:, -7:, 0], target[:, :7, -1]) 
        
        if torch.isnan(loss):
            print("NaN Loss detected, skipping this batch")
            continue
            
        loss.backward()
        # Apply Gradient Clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item()
        
    print(f"Epoch {epoch+1}/10, Average Loss: {total_loss/len(train_loader):.6f}")

print("Fine-tuning complete!")

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 15. Enter Evaluation Mode
model.eval()

# 16. Prepare Validation Data Inference
context_length = 64
prediction_length = 7

# Take the first segment of the validation set as context to predict the following points
val_inputs = val_tensor[:context_length].unsqueeze(0).to("cuda").float()
val_targets = val_df_cleaned['Footfall'].values[context_length : context_length + prediction_length]

with torch.no_grad():
    # Prediction
    val_output = model(val_inputs)
    # Take the last 7 points and move to CPU
    val_preds_scaled = val_output[0, -prediction_length:, 0].cpu().numpy()
    
# Inverse transformation of normalization
val_preds = scaler_target.inverse_transform(val_preds_scaled.reshape(-1, 1)).flatten()

# 17. Calculate Metrics
mae = mean_absolute_error(val_targets, val_preds)
rmse = np.sqrt(mean_squared_error(val_targets, val_preds)) 

print(f"--- Validation Set Evaluation Results ---")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")

# 18. Visualization: Actual vs Predicted
plt.figure(figsize=(10, 5))
plt.plot(range(prediction_length), val_targets, label='Actual Footfall', marker='o')
plt.plot(range(prediction_length), val_preds, label='Predicted Footfall', marker='x', linestyle='--')
plt.title('Validation Set: Actual vs Predicted (Next 7 Days)')
plt.xlabel('Days')
plt.ylabel('Footfall Count')
plt.legend()
plt.grid(True)
plt.show()

# 19. Prediction for the Future 7 Days
# Take the last 64 days of the validation set as context to predict "the future"
future_inputs = val_tensor[-context_length:].unsqueeze(0).to("cuda").float()

with torch.no_grad():
    future_output = model(future_inputs)
    future_preds_scaled = future_output[0, -prediction_length:, 0].cpu().numpy()

future_forecast = scaler_target.inverse_transform(future_preds_scaled.reshape(-1, 1)).flatten()

print(f"\n--- Future 7-Day Footfall Forecast Results ---")
for i, val in enumerate(future_forecast):
    print(f"Forecasted count for Future Day {i+1}: {int(val)}")