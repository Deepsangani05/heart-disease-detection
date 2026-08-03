# 🩺 Heart Disease Detection Assistant

A modern, interactive Streamlit application that uses a custom-built Logistic Regression model with L2 regularization to predict the likelihood of heart disease in patients based on clinical features.

Developed as a project for **M.Sc. IT (AI & ML) Semester 1**.

---

## 🚀 Features

- **Interactive UI**: Enter clinical details such as age, blood pressure, cholesterol, thalassemia, etc., and get instant predictions.
- **Custom Logistic Regression Model**: The prediction pipeline is powered by a custom-written Logistic Regression algorithm with L2 regularization, ensuring transparency and educational value without relying on prepackaged classifier models for inference.
- **Robust Preprocessing**: Integrates automated outlier removal, handling of missing values, and Standard Scaling matching the training distribution.
- **Academic Documentation**: Includes project documentation (`Sem_1documentation.pdf`) and the presentation slide deck (`sem1 ppt.pdf`).

---

## 🛠️ Technology Stack

- **Frontend**: Streamlit
- **Data Manipulation**: NumPy, Pandas
- **Visualization**: Matplotlib, Seaborn
- **Preprocessing**: Scikit-learn (StandardScaler, train_test_split)
- **Image Handling**: Pillow (PIL)

---

## 📋 Features Utilized in Prediction

The model uses the following patient details:
1. **Age**: Age of the patient.
2. **Sex**: 1 = Male, 0 = Female.
3. **Chest Pain Type (cp)**: 0 = Typical Angina, 1 = Atypical Angina, 2 = Non-Anginal Pain, 3 = Asymptomatic.
4. **Resting Blood Pressure (trestbps)**: Blood pressure in mm Hg.
5. **Cholesterol (chol)**: Serum cholesterol in mg/dl.
6. **Max Heart Rate Achieved (thalach)**: Maximum heart rate achieved during exercise.
7. **Exercise-Induced Angina (exang)**: 1 = Yes, 0 = No.
8. **Oldpeak**: ST depression induced by exercise relative to rest.
9. **Slope**: Slope of peak exercise ST segment.
10. **Ca**: Number of major vessels (0-4) colored by fluoroscopy.
11. **Thal**: Thalassemia (1 = Normal, 2 = Fixed Defect, 3 = Reversible Defect).

*(Note: Features `fbs` and `restecg` were dropped during data cleaning to optimize model variance).*

---

## 💻 Installation & Setup

### Prerequisites
- Python 3.8 or higher.
- A virtual environment is recommended.

### Step-by-Step Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/Deepsangani05/heart-disease-detection.git
   cd heart-disease-detection
   ```

2. **Set up a Virtual Environment**:
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏃‍♂️ Running the Application

Launch the Streamlit dashboard:
```bash
streamlit run app.py
```
Open the local URL displayed in the terminal (typically `http://localhost:8501`) to interact with the model.

---

## 📁 Repository Structure

```
.
├── .gitignore               # Ignored local environments and check-points
├── README.md                # Project documentation (this file)
├── app.py                   # Streamlit web application & training logic
├── heart_disease_data.csv   # Heart disease dataset
├── heart_image.jpg          # UI display image
├── model_exploration.ipynb  # Jupyter notebook containing data science/model exploration
├── Sem_1documentation.pdf   # Semester 1 project documentation (PDF)
├── Sem_1documentation.docx  # Semester 1 project documentation (Word)
├── sem1 ppt.pdf             # Semester 1 presentation slides (PDF)
└── updated Project PPT-1.docx # Presentation source file (Word)
```

---

## 📄 License & Attribution

This project is open-source and intended for academic showcase. Dataset sourced from standard heart disease repositories.
