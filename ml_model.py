import numpy as np
import pandas as pd
import sklearn.metrics
import sklearn.model_selection
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn import linear_model
import warnings
from sklearn.exceptions import ConvergenceWarning

def preprocessor_data(df):
    # # Identify feature types
    categorical_cols = ['gender', 'smoking_history']
    numerical_cols = ['age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 'blood_glucose_level']

    # # Convert 'gender' column to binary (1 for male, 0 for female)
    df['gender'] = df['gender'].apply(lambda x: 1 if x.lower() == 'male' else 0)
    # Convert 'smoking_history' column to integers using label encoding
    smoking_mapping = {label: idx for idx, label in enumerate(df['smoking_history'].unique())}
    df['smoking_history'] = df['smoking_history'].map(smoking_mapping)
    # # Define preprocessing pipeline
    # preprocessor = ColumnTransformer([
    #     ('num', 'passthrough', numerical_cols),  # Keep numerical columns as is
    #     ('cat', SimpleImputer(strategy='most_frequent'), categorical_cols)  # Convert categorical columns to numeric using most frequent value
    # ])

    # Transform data
    X = df.iloc[:, :-1].values  # All columns except the last one are inputs
    y = df.iloc[:, -1].values  # The last column is the target
    # Train/Test Split
    X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y, test_size=0.2)

    return (X_train, X_test, y_train, y_test)


def train_model_warmup(X_train,X_test,y_train,y_test, max_iter):
    # Define Autoencoder
    warnings.simplefilter("ignore", ConvergenceWarning)
    model = linear_model.RidgeClassifier(alpha=0.5)

    # Train autoencoder (Reconstruction Task)
    model = model.fit(X_train, y_train)
    print(f"Weights: {model.coef_}")
    y_pred = model.predict(X_test)
    score = sklearn.metrics.accuracy_score(y_test,y_pred)
    # Print the confidence score
    print(f" Accuracy Score: {score}")
    return [model.coef_, model.intercept_]


def train_model(X_train,X_test,y_train,y_test, parameters, max_iter):
    warnings.simplefilter("ignore", ConvergenceWarning)
    new_model = linear_model.RidgeClassifier(alpha=0.5)

    new_model.coef_ = parameters[0]  # Copy weight matrices
    new_model.intercept_ = parameters[1]  # Copy biases

    new_model.fit(X_train, y_train)
    # Train autoencoder (Reconstruction Task)
    new_model = new_model.fit(X_train, y_train)
    y_pred = new_model.predict(X_test)
    score = sklearn.metrics.accuracy_score(y_test,y_pred)
    # Print the confidence score
    print(f" Accuracy Score: {score}")
    return [new_model.coef_, new_model.intercept_]