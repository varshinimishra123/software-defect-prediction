# 💻 AI Software Defect Prediction Dashboard

An end-to-end Machine Learning system that predicts defect-prone software modules using software quality metrics and provides an interactive web dashboard for risk analysis.

---

## 🚀 Live Demo

🔗 **Try the App Here:**
https://software-defect-prediction-3wfps53hw9rdlmv4rt8kpj.streamlit.app/

---

## 📌 Problem Statement

Software systems often contain hidden defects that can lead to failures, increased maintenance cost, and reduced reliability.
Manual code review is time-consuming and cannot efficiently identify high-risk modules.

This project aims to build an AI-based system that predicts defect-prone software modules using machine learning techniques and visualizes risk insights through an interactive dashboard.

---

## 🎯 Features

* Predicts defect probability of software modules
* Handles imbalanced datasets using SMOTE
* Uses Random Forest classifier for accurate predictions
* Interactive Streamlit web dashboard
* CSV upload support for bulk analysis
* Visualization charts for defect distribution
* Real-time predictions with probability scores
* Fully deployed online

---

## 🧠 Machine Learning Approach

### Dataset

* NASA PROMISE Software Defect Dataset
* Contains software quality metrics such as:

  * Lines of Code (LOC)
  * Cyclomatic Complexity
  * Halstead Metrics
  * Code Structure Metrics

---

### Data Preprocessing

* Missing value handling
* Feature scaling using StandardScaler
* Class imbalance handled using SMOTE

---

### Model Used

**Random Forest Classifier**

Chosen because:

* Handles high-dimensional data well
* Robust to noise
* Provides strong performance for classification tasks

---

### Model Performance

* Recall (Defect Detection): ~93%
* Precision: ~89%
* Balanced classification performance

---

## 📊 Dashboard Capabilities

The Streamlit app allows users to:

1. Upload software metrics dataset (CSV)
2. Automatically predict defect probability
3. View risk analysis results
4. Visualize:

   * Defect distribution charts
   * Probability histograms
   * Summary metrics

---

## 🛠️ Tech Stack

* Python
* Scikit-learn
* Pandas & NumPy
* Matplotlib
* Streamlit
* SMOTE (imbalanced-learn)

---

## 📂 Project Structure

```
software-defect-prediction/
│── app.py
│── defect_model.pkl
│── scaler.pkl
│── requirements.txt
│── README.md
```

---

## ⚙️ How to Run Locally

1. Clone the repository
2. Install dependencies:

```
pip install -r requirements.txt
```

3. Run the app:

```
streamlit run app.py
```

---

## 🌍 Deployment

The application is deployed using **Streamlit Cloud** for real-time predictions.

---

## 🔮 Future Enhancements

* Automatic extraction of software metrics from source code files
* Integration with code repositories (GitHub)
* Advanced visualization dashboards
* Model explainability using SHAP

---

## 👩‍💻 Author

**Varshini Mishra**
Computer Science Engineering Student
Machine Learning & Software Engineering Enthusiast

---
