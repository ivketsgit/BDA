import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings
from sklearn.exceptions import ConvergenceWarning

def preprocessor_data(df):
    # Identify feature types
    categorical_cols = ['Name', 'Gender', 'Blood Type', 'Medical Condition', 'Doctor', 'Hospital', 'Insurance Provider', 'Admission Type', 'Medication', 'Test Results']
    numerical_cols = ['Age', 'Billing Amount', 'Room Number']

    # Convert date columns to numerical (days since admission)
    date_cols = ['Date of Admission', 'Discharge Date']
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')
        df[col] = (df[col] - df[col].min()).dt.days  # Convert to number of days

    # Define preprocessing pipeline
    preprocessor = ColumnTransformer([
        ('num', MinMaxScaler(), numerical_cols + date_cols),  # Scale numerical & date columns
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)  # Encode categorical columns
    ])

    # Transform data
    X = preprocessor.fit_transform(df)
    
    # Train/Test Split
    
    print(X.shape)

    train_size = int(0.8 * X.shape[0])  # 80% training data
    X_train, X_test = X[:train_size,0:20000], X[train_size:,0:20000]

    X_train = X_train.toarray()
    X_test = X_test.toarray()

    return (X_train, X_test) 


def train_autoencoder_warmup(preprocessed_data, max_iter):
    X_train, X_test = preprocessed_data
    # X = preprocessed_data

    # # Train/Test Split
    # train_size = 7000 #int(0.8 * len(X))  # 80% training data
    # X_train, X_test = X[:train_size,0:20000], X[train_size:,0:20000]
    # print(X_train.shape, X_test.shape)

    # X_train = X_train.toarray()
    # X_test = X_test.toarray()
    # print(X_train.shape, X_test.shape)
    
    # # print("X_train shape:", np.shape(X_train))
    # # print("X_train type:", type(X_train))

    # Define Autoencoder
    warnings.simplefilter("ignore", ConvergenceWarning)
    autoencoder = MLPRegressor(hidden_layer_sizes=(10, 6, 10),  # Encoder: N → 10 → 6 → 10 → N
                            activation='relu',
                            solver='adam',
                            max_iter=max_iter,
                            random_state=42)

    # Train autoencoder (Reconstruction Task)
    autoencoder.fit(X_train, X_train)

    # Evaluate reconstruction error (MSE)
    mse = np.mean((autoencoder.predict(X_test) - X_test) ** 2)
    print(f"Reconstruction MSE: {mse}")

    return [autoencoder.coefs_, autoencoder.intercepts_]


def train_autoencoder(preprocessed_data, parameters, max_iter):
    X_train, X_test = preprocessed_data

    warnings.simplefilter("ignore", ConvergenceWarning)
    new_model = MLPRegressor(hidden_layer_sizes=(10, 6, 10),  # Encoder: N → 10 → 6 → 10 → N
                            activation='relu',
                            solver='adam',
                            max_iter=max_iter,
                            random_state=42)

    new_model.coefs_ = parameters[0]  # Copy weight matrices
    new_model.intercepts_ = parameters[1]  # Copy biases

    new_model.fit(X_train, X_train)

    mse = np.mean((new_model.predict(X_test) - X_test) ** 2)
    print(f"Reconstruction MSE: {mse}")

    return [new_model.coefs_, new_model.intercepts_]