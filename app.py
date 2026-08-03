import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from PIL import Image
import streamlit as st

# Load the dataset
heart_df = pd.read_csv('heart_disease_data.csv')

# Fill missing values with the mean
heart_df.fillna(heart_df.mean(), inplace=True)

# Function to remove outliers
def remove_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

# Apply outlier removal for numeric columns (without 'fbs' and 'restecg')
outlier_columns = ['trestbps', 'chol', 'thalach', 'oldpeak', 'ca', 'thal']

for col in outlier_columns:
    heart_df = remove_outliers(heart_df, col)

# Remove 'fbs' and 'restecg' columns from the dataset
heart_df = heart_df.drop(columns=['fbs', 'restecg'])

# Preprocess the data
X = heart_df.drop('target', axis=1)
Y = heart_df['target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.3, random_state=42)

# Scale the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define the sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Train the model with L2 regularization
def fit(data, target, learning_rate=0.001, iterations=5000, lambda_reg=0.1):
    n_samples, n_features = data.shape
    weights = np.zeros(n_features)
    bias = 0

    for i in range(iterations):
        linear_model = np.dot(data, weights) + bias
        y_pred = sigmoid(linear_model)

        dw = (np.dot(data.T, (y_pred - target)) + lambda_reg * weights) * (2 / n_samples)
        db = np.sum(y_pred - target) * (2 / n_samples)

        weights -= learning_rate * dw
        bias -= learning_rate * db

    return weights, bias

# Define the predict function
def predict(data, weights, bias):
    linear_model = np.dot(data, weights) + bias
    y_pred = sigmoid(linear_model)
    return [1 if i > 0.5 else 0 for i in y_pred]

# Train the custom logistic regression model
weights, bias = fit(X_train_scaled, y_train.to_numpy(), learning_rate=0.001, iterations=5000, lambda_reg=0.1)

# Streamlit app title
st.title("Heart Disease Detection")

# Add an image and description
col1, col2 = st.columns([1, 3])
with col1:
    img = Image.open('heart_image.jpg')  # Add the path to your heart image
    st.image(img, width=300)

with col2:
    st.write("Provide the patient's details to predict the likelihood of heart disease.")

# Input fields for patient data
# Input fields for patient data (remove fbs and restecg)
age = st.number_input("Age", min_value=0, max_value=120, step=1, value=50)
sex = st.selectbox("Sex (1 = Male, 0 = Female)", [1, 0])
cp = st.selectbox("Chest Pain Type (0 = Typical Angina, 1 = Atypical Angina, 2 = Non-Anginal Pain, 3 = Asymptomatic)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure (in mm Hg)", min_value=0, max_value=300, step=1, value=120)
chol = st.number_input("Cholesterol (mg/dl)", min_value=0, max_value=600, step=1, value=200)
thalach = st.number_input("Max Heart Rate Achieved", min_value=0, max_value=250, step=1, value=150)
exang = st.selectbox("Exercise-Induced Angina (1 = Yes, 0 = No)", [1, 0])
oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=10.0, step=0.1, value=1.0)
slope = st.selectbox("Slope of Peak Exercise ST Segment (0 = Upsloping, 1 = Flat, 2 = Downsloping)", [0, 1, 2])
ca = st.number_input("Number of Major Vessels Colored by Fluoroscopy (0-4)", min_value=0, max_value=4, step=1, value=0)
thal = st.selectbox("Thalassemia (1 = Normal, 2 = Fixed Defect, 3 = Reversible Defect)", [1, 2, 3])

# Collect the input data (remove fbs and restecg from here)
patient_data = [age, sex, cp, trestbps, chol, thalach, exang, oldpeak, slope, ca, thal]

if st.button("Predict"):
    # Convert input data into a DataFrame (matching the format of the original dataset)
    input_data = pd.DataFrame([patient_data], columns=['age', 'sex', 'cp', 'trestbps', 'chol', 'thalach', 
                                                      'exang', 'oldpeak', 'slope', 'ca', 'thal'])

    # 1. Handle missing values (if any)
    input_data.fillna(input_data.mean(), inplace=True)

    # 2. Apply outlier removal (just like the dataset preprocessing)
    for col in outlier_columns:
        input_data = remove_outliers(input_data, col)

    # 3. Scale the input data
    input_data_scaled = scaler.transform(input_data)

    # 4. Make the prediction using the trained model
    prediction = predict(input_data_scaled, weights, bias)

    # 5. Show the result
    result = "Probability of Heart Disease" if prediction[0] == 1 else "No Heart Disease"
    st.subheader(f"Prediction: {result}")
