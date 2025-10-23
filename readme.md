## 📌 Project Overview
This project aims to **predict industrial faults** using a **Stacking Ensemble Model** that combines multiple machine learning algorithms for enhanced accuracy and generalization.  
The goal is to classify the type of fault occurring in an industrial process based on sensor readings and other features from the dataset.

---

## 📂 Dataset
**File Used:** `Industrial_fault_detection.csv`

The dataset contains sensor and process measurements labeled with one of four possible fault types:
- **0:** No Fault (Normal condition)  
- **1:** Fault Type 1  
- **2:** Fault Type 2  
- **3:** Fault Type 3  

Each row represents an observation of process parameters and the corresponding fault label.

---

## ⚙️ Data Preprocessing
- Data was **balanced** using **oversampling** to ensure equal representation of all fault types.  
- Features were **scaled** using `MinMaxScaler` to normalize input values between 0 and 1.  
- The dataset was **split** into training and test sets for model evaluation.

---

## 🧠 Model Architecture

A **Stacking Classifier** was implemented with the following structure:

### 🔹 Base Learners
1. **XGBoost Classifier**
   - Parameters:
     - `max_depth=4`, `learning_rate=0.1`
     - `n_estimators=100`
     - `subsample=0.8`, `colsample_bytree=0.8`
     - `reg_alpha=0.5`, `reg_lambda=1.5`

2. **Random Forest Classifier**
   - Parameters:
     - `n_estimators=100`, `max_depth=8`
     - `class_weight='balanced'`

### 🔹 Meta Learner
- **Logistic Regression** (Final Estimator)
  - Parameters:
    - `C=0.5`, `class_weight='balanced'`, `max_iter=1000`

---

## 🚀 Model Training and Evaluation

The model was trained using 5-fold cross-validation (`cv=5`) and evaluated on both training and test sets.

### 📈 Results Summary

| Metric | Training | Testing |
|:--|:--:|:--:|
| **Accuracy** | 97.97% | 89.48% |
| **Macro F1-Score** | 0.98 | 0.89 |
| **Weighted F1-Score** | 0.98 | 0.89 |

---

## 🧾 Classification Report

### **Train Set**
| Class | Precision | Recall | F1-Score |
|:------|:----------:|:-------:|:---------:|
| 0 | 0.96 | 0.97 | 0.96 |
| 1 | 0.99 | 0.98 | 0.98 |
| 2 | 0.99 | 0.98 | 0.99 |
| 3 | 0.99 | 0.98 | 0.99 |

### **Test Set**
| Class | Precision | Recall | F1-Score |
|:------|:----------:|:-------:|:---------:|
| 0 | 0.82 | 0.77 | 0.79 |
| 1 | 0.94 | 0.94 | 0.94 |
| 2 | 0.88 | 0.90 | 0.89 |
| 3 | 0.94 | 0.97 | 0.95 |

---

## 🔍 Confusion Matrix
The confusion matrix below visualizes model performance on the test set.

![Confusion Matrix](ConfusionMatrix.png)

---

## 💾 Model Saving
After training, the model and scaler were serialized for deployment:

```python
joblib.dump(stack_model, "Final_Model.pkl")
joblib.dump(scaler, "final_scaler.pkl")
```

## 📁 Project Structure
```python
📦 Industrial_Fault_Detection
├── Industrial_fault_detection.csv
├── main.ipynb
├── Final_Model.pkl
├── final_scaler.pkl
├── README.md
└── requirements.txt
```

## 👨‍💻 Author
Made by Kartikeya.