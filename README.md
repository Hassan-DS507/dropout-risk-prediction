# Gym Membership Dropout Risk Prediction

![Python](https://img.shields.io/badge/Python-3.10-blue.svg) ![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-1.5-orange.svg) ![Pandas](https://img.shields.io/badge/Pandas-2.2-yellow.svg) ![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

This repository contains the code and documentation for a machine learning model designed to predict member churn in a fitness application. The model analyzes user engagement patterns to identify members at a high risk of discontinuing their subscription, providing the business with actionable intelligence to drive retention efforts.

---

### Table of Contents
1.  [Business Problem & Objective](#-business-problem--objective)
2.  [Dataset Overview](#-dataset-overview)
3.  [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
4.  [Methodology](#-methodology)
5.  [Model Performance](#-model-performance)
6.  [Repository Structure](#-repository-structure)
7.  [Setup & Usage](#-setup--usage)
8.  [Actionable Recommendations](#-actionable-recommendations)
9.  [Future Enhancements](#-future-enhancements)

---

### 🎯 Business Problem & Objective

Customer churn is a critical challenge in the subscription-based fitness industry. The cost of acquiring a new member often exceeds the cost of retaining an existing one.

The objective of this project, as outlined by the CTO of X-Clan Company, is to develop a robust classification model that predicts dropout risk based on **session frequency, time spent, and progress logs**. This allows the business to transition from a reactive to a **proactive retention strategy**, targeting at-risk members with personalized interventions before they decide to cancel.

---

###  Dataset Overview

The model was trained and evaluated on a synthetic dataset designed to realistically simulate user behavior in a fitness app.

* **Source**: Programmatically generated using Python.
* **Size**: 1,000 user profiles with 9 initial features.
* **Target Balance**: The dataset is highly balanced, with **49.7%** of users labeled as dropouts (`dropout = 1`) and **50.3%** as active (`dropout = 0`).

**Feature Description:**

| Feature | Type | Description |
| :--- | :--- | :--- |
| `user_id` | Integer | Unique user identifier. |
| `age` | Integer | The user's age. |
| `gender` | Categorical | The user's gender (Male/Female). |
| `sessions_per_week` | Integer | The average number of gym sessions per week. |
| `avg_session_duration` | Float | The average length of a workout session in minutes. |
| `progress_score` | Float | A composite metric representing fitness progress. |
| `mood_after` | Categorical | The user's self-reported mood post-workout. |
| `injury` | Categorical | Any reported workout-related injuries. |
| **`dropout`** | **Binary** | **Target variable: `1` for Yes, `0` for No.** |

---

###  Exploratory Data Analysis (EDA)

Visual analysis of the data revealed several key behavioral trends:

-   **Session Frequency is a Critical Indicator**: The most significant finding is the strong negative correlation between weekly session frequency and the dropout rate. Members attending **0-1 sessions per week have a near-100% dropout rate**, which falls dramatically as engagement increases. This confirms that consistent attendance is the primary driver of retention.
-   **Typical Engagement**: Most users are moderately engaged, typically attending **3 to 4 sessions per week**.
-   **Progress Distribution**: User progress scores follow a normal (bell-curve) distribution, indicating that most members make steady, moderate progress.

![Average Dropout Rate by Sessions per Week Bucket](image_362eb9.png)
![Distribution of Sessions per Week](image_362e40.png)

---

### 🛠 Methodology

The project followed a structured machine learning workflow to ensure robust and reliable results.

#### 1. Data Preprocessing
-   **Handling Missing Values**: The `injury` column had a significant number of null values, which were imputed with the string `'None'`, assuming an absence of entry indicates no injury.
-   **Categorical Feature Encoding**: Categorical variables (`gender`, `mood_after`, `injury`) were transformed into a numerical format suitable for modeling using **One-Hot Encoding**.
-   **Feature Scaling**: All numerical features were standardized using `StandardScaler` to prevent features with larger scales from dominating the model's learning process.

#### 2. Modeling and Tuning
-   **Algorithm Selection**: An initial **Support Vector Classifier (SVC)** was trained, but its recall for the dropout class was suboptimal (53-58%). To improve the model's ability to correctly identify true dropouts, a **Random Forest Classifier** was selected for its robustness and superior performance with tabular data.
-   **Hyperparameter Optimization**: `GridSearchCV` with 5-fold cross-validation was employed to systematically search for the optimal hyperparameter combination for the Random Forest model. The search focused on parameters like `n_estimators`, `max_depth`, and `min_samples_split`. The `class_weight='balanced'` parameter was also used to ensure the model did not favor the majority class, despite the dataset's balance.

---

### Model Performance

The final, optimized **Random Forest Classifier** achieved a strong and balanced performance on the unseen test set.

-   **Overall Accuracy**: **74.5%**

**Final Model Classification Report:**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **0 (Active)** | 0.68 | 0.91 | 0.78 | 98 |
| **1 (Dropout)** | **0.87** | 0.59 | 0.70 | 102 |
| **Overall** | 0.78 | 0.74 | 0.74 | 200 |

**Performance Insights:**
-   **High Precision for Dropout Prediction**: The model's **87% precision** on the 'Dropout' class is its strongest asset. This means that when the model predicts a member will leave, it is correct 87% of the time. This high level of certainty minimizes the risk of wasting resources on members who were not actually at risk.
-   **Strong Recall for Active Members**: With a **91% recall** for the 'Active' class, the model is excellent at correctly identifying loyal members, ensuring they are not unnecessarily targeted with retention offers.

---

### Repository Structure

```
dropout-risk-prediction/
├── data/
│   └── generated_gym_data.csv
├── model/
│   └── dropout_model.ipynb
├── report/
│   └── dropout_risk_report.pdf
├── README.md
└── requirements.txt
```

---

###  Setup & Usage

To replicate the analysis and run the model, please follow these steps:

1.  **Clone the Repository**
    ```bash
    git clone [https://github.com/YOUR_USERNAME/dropout-risk-prediction.git](https://github.com/YOUR_USERNAME/dropout-risk-prediction.git)
    cd dropout-risk-prediction
    ```

2.  **Create a Virtual Environment (Recommended)**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the Notebook**
    The main analysis and modeling code is located in the `model/` directory.
    ```bash
    jupyter notebook model/dropout_model.ipynb
    ```

---

###  Actionable Recommendations

Based on the model's performance and EDA findings, we recommend:
1.  **Deploying a Member Risk Scoring System**: Use the model to generate a weekly "dropout risk" score for each active member.
2.  **Launching a Proactive Engagement Campaign**: Target members with high-risk scores, particularly those with low `sessions_per_week`, with personalized interventions like:
    -   Special offers or class discounts.
    -   Personalized check-ins from trainers.
    -   Recommendations for new workout plans to boost engagement.

---

### Future Enhancements

-   **Train on Real-World Data**: Validate and retrain the model using historical data from the gym's actual user base to improve real-world accuracy.
-   **Expand Feature Set**: Incorporate additional data points such as membership tier, class attendance records, in-app social interactions, and payment history.
-   **Model Deployment**: Package the model and deploy it as a REST API for seamless integration with the company's internal CRM or marketing automation tools.

---
