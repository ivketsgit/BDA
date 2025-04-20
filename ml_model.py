import numpy as np
import pandas as pd
import sklearn.metrics
import sklearn.model_selection
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn import linear_model
import warnings
from sklearn.exceptions import ConvergenceWarning

def preprocessor_data(df):
    categorical_cols = ['gender', 'smoking_history']
    numerical_cols = ['age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 'blood_glucose_level']

    # Encode categorical features
    df['gender'] = df['gender'].apply(lambda x: 1 if x.lower() == 'male' else 0)
    smoking_mapping = {label: idx for idx, label in enumerate(df['smoking_history'].unique())}
    df['smoking_history'] = df['smoking_history'].map(smoking_mapping)

    # Randomly shuffle the target column to make learning harder
    df.iloc[:, -1] = np.random.permutation(df.iloc[:, -1].values)

    # Separate inputs and target
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Ensure at least 2 classes
    for attempt in range(10):
        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
            X, y, test_size=0.990, random_state=42 + attempt
        )
        if len(np.unique(y_train)) > 1:
            break
    else:
        raise ValueError("Training data contains only one class.")

    # Scale numerical features
    scaler = StandardScaler()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

    return X_train, X_test, y_train, y_test

def train_model_warmup(X_train,X_test,y_train,y_test, max_iter):
    # Define Autoencoder
    warnings.simplefilter("ignore", ConvergenceWarning)
    model = SGDClassifier(loss='log_loss', max_iter=1, tol=1e-3)

    # Train autoencoder (Reconstruction Task)
    model = model.fit(X_train, y_train)
    print(f"Model coefficients after training: {model.coef_}")
    y_pred = model.predict(X_test)
    score = sklearn.metrics.accuracy_score(y_test,y_pred)
    # Print the confidence score
    print(f" Accuracy Score: {score}")
    return [model.coef_, model.intercept_], score

def train_model(X_train,X_test,y_train,y_test, parameters, max_iter):
    warnings.simplefilter("ignore", ConvergenceWarning)
    new_model = SGDClassifier(loss='log_loss', max_iter=1, tol=1e-3)

    # Train the model (Reconstruction Task)
    new_model.partial_fit(X_train, y_train,classes=np.array([0,1]))
    print(f"Model coefficients after training: {new_model.coef_}")
    y_pred = new_model.predict(X_test)
    score = sklearn.metrics.accuracy_score(y_test,y_pred)
    # Print the confidence score
    print(f" Accuracy Score: {score}")
    return [new_model.coef_, new_model.intercept_], score