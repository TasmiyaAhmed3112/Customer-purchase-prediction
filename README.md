# 🛒 Customer Purchase Prediction

## 📌 Project Overview

Customer Purchase Prediction is a Machine Learning project that aims to predict whether an online shopper will make a purchase based on their browsing behaviour and session-related activities.

The project uses the **Online Shoppers Purchasing Intention Dataset** to analyse customer behaviour and identify patterns that influence purchasing decisions.

By predicting purchase intentions, businesses can better understand their customers, improve marketing strategies, and optimise the online shopping experience.

## 🎯 Objectives

- Analyse online shopper behaviour and purchasing patterns.
- Perform Exploratory Data Analysis (EDA) to identify important trends and relationships.
- Preprocess and transform data for machine learning.
- Build and compare multiple classification models.
- Evaluate model performance using appropriate classification metrics.
- Identify the best-performing model for predicting customer purchases.

## 📊 Dataset

**Dataset:** https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

The dataset contains information about online shopping sessions.

| Attribute         | Details           |
|------------------ |-------------------|
| Initial records   | 12,330            |
| Features          | 17 input features |
| Target variable   | Revenue           |
| Problem type      | Binary Classification |
| Purchase sessions | Approximately 15.63% |

The target variable, `Revenue`, indicates whether a visitor completed a purchase.

- `True` – Purchase made.
- `False` – No purchase made.

The dataset includes numerical and categorical features related to:
- Page visits and browsing duration.
- Administrative, informational, and product-related activities.
- Bounce rates and exit rates.
- Traffic type and visitor type.
- Month and special day information.

## ⚙️ Project Workflow

The project follows these major stages:

1. **Data Understanding:** Understanding the dataset, its structure, features, and target variable.
2. **Exploratory Data Analysis:** Analysing distributions, relationships, patterns, and purchasing behaviour.
3. **Data Cleaning:** Identifying and removing duplicate records and handling data inconsistencies.
4. **Feature Engineering:** Encoding categorical variables and preparing numerical features.
5. **Data Preprocessing:** Splitting the dataset into training and testing sets and standardising numerical features.
6. **Model Building:** Training and comparing different classification algorithms.
7. **Model Evaluation:** Evaluating models using accuracy, precision, recall, F1-score, and ROC-AUC.

## 🤖 Machine Learning Models

The following classification algorithms were implemented and compared:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier

After comparing their performance, **Gradient Boosting** was selected as the final model.

## 📈 Model Performance

The selected Gradient Boosting model achieved the following results:

| Evaluation Metric | Score  |
|-------------------|--------|
| Accuracy          | 90.49% |
| Precision         | 72%    |
| Recall            | 64%    |
| F1-Score          | 68%    |
| ROC-AUC           | 93.64% |

These metrics provide insights into the model's ability to identify purchasing customers while accounting for the imbalance between purchase and non-purchase sessions.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Development Environment:** Jupyter Notebook




## 💡 Key Learnings

- Understanding customer purchasing behaviour through data analysis.
- Handling imbalanced classification datasets.
- Performing feature engineering and preprocessing.
- Implementing and comparing multiple machine learning algorithms.
- Evaluating classification models using multiple performance metrics.
- Understanding the importance of model selection beyond accuracy.

## 🔮 Future Improvements

- Experiment with additional classification algorithms.
- Explore hyperparameter tuning to improve model performance.
- Develop an interactive interface for predicting customer purchase intentions.
- Integrate the trained model into a web application.

## 👩‍💻 Author

Tasmiya Ahmed

Machine Learning | Data Analytics | Python

