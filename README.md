# 🛡️ End-to-End Credit Card Fraud Detection System

A production-grade Machine Learning ecosystem designed to identify fraudulent transactions in real-time. This project demonstrates a full MLOps lifecycle, from handling extreme class imbalance to deploying a decoupled API and a reactive dashboard.

---
## 🌐 Live Demo
https://credit-card-fraud-detection-system-r7prm9ypf8mf39grrayapb.streamlit.app/
---

## 📋 Business Problem
Credit card fraud costs the industry billions annually. The challenge lies in the **extreme class imbalance**: legitimate transactions outnumber fraudulent ones by 99.8%. This project builds a model that doesn't just look for patterns, but specifically learns to identify the "needle in the haystack" using advanced sampling and ensemble methods.

## 🚀 Key Technical Features
* **Model:** XGBoost Classifier optimized via `GridSearchCV`.
* **Imbalance Management:** Implemented **SMOTE** (Synthetic Minority Over-sampling Technique) to address the 0.17% fraud class distribution.
* **Architecture:** * **Backend:** FastAPI with Pydantic validation for high-performance, type-safe inference.
    * **Frontend:** Streamlit "Service Dashboard" featuring a sidebar-controlled demo mode.
* **Robustness:** Automated feature alignment logic to ensure the frontend inputs always match the model's expected 30-feature schema.

## 📂 Repository Structure
| File | Description |
| :--- | :--- |
| `train.py` | Data cleaning, SMOTE application, and model training logic. |
| `inference.py` | Modular prediction logic and data scaling for production. |
| `main.py` | FastAPI gateway for RESTful model serving. |
| `app.py` | Streamlit dashboard with "Load Random Sample" demo features. |
| `requirements.txt` | Minimalist dependency list for environment stability. |
| `scaler.pkl` | The fitted StandardScaler artifact. |
| `xgboost_grid_search_model.pkl` | The final tuned XGBoost model. |

## 🛠️ Installation & Setup
1. **Clone the Repo:**
   ```bash
   git clone [https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git)
   cd Credit-Card-Fraud-Detection-System
   ```

## Install Dependencies:
`pip install -r requirements.txt`

## Data Source:
Due to file size limits, the raw data is not hosted here. Please download creditcard.csv from Kaggle and place it in the project root folder.
## ⚙️ Technical Decisions: Why `demo_data.csv`?
In the local version of this project, the model interacts with the full `creditcard.csv` dataset (284,000+ rows, ~150MB). However, for the **Live Cloud Deployment**, I implemented a `demo_data.csv` strategy for the following reasons:
1. **Storage Optimization:** GitHub has a 100MB file limit. By using a curated subset, the repository remains lightweight and easy to clone.
2. **Memory Efficiency:** Streamlit Community Cloud has limited RAM. Loading a 150MB file into memory for every user session can lead to slow performance or application crashes.
3. **Balanced Representation:** The demo file was specifically sampled to include a 50/50 split of Fraudulent and Legitimate cases. This ensures that the "Random Sample" buttons always provide a meaningful test case for the user, regardless of how rare fraud is in the original dataset.
4. **Latency Reduction:** Smaller files mean faster `pd.read_csv` operations, providing a "snappy" and responsive user experience during live demos.

## 🚦 How to Run the System
You will need two separate terminal windows open at the same time:
1. **Step 1:** Launch the Backend API
* `uvicorn main:app --reload`
2. **Step 2:** Launch the Frontend Dashboard
* `streamlit run app.py`

## 📊 Dashboard Capabilities
* Instant Demo Buttons: One-click loading of real Fraud (Class 1) or Legitimate (Class 0) cases directly from the dataset.
* Zero Manual Typing: Automatically populates all 30 features (Time, Amount, V1-V28) into the UI.
* Confidence Metrics: Visual progress bars showing the probability of fraud as calculated by the XGBoost engine.
* Professional Layout: Sidebar controls for a "pinned" navigation experience while testing.
