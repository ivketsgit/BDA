import numpy as np
import pandas as pd
import sklearn.model_selection
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings
from sklearn.exceptions import ConvergenceWarning

def preprocessor_data(df):
    # Identify feature types
    categorical_cols = ['gender', 'smoking_history']
    numerical_cols = ['age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 'blood_glucose_level']

    # Define preprocessing pipeline
    preprocessor = ColumnTransformer([
        ('num', MinMaxScaler(), numerical_cols),  # Scale numerical columns
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)  # Encode categorical columns
    ])

    # Transform data
    X = preprocessor.fit_transform(df.iloc[:, :-1])  # All columns except the last one are inputs
    y = df.iloc[:, -1].values  # The last column is the target

    # Train/Test Split
    X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y, test_size=0.2, random_state=42)

    return (X_train, X_test, y_train, y_test)


def train_autoencoder_warmup(X_train,X_test,y_train,y_test, max_iter):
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
    autoencoder.fit(X_train, y_train)

    # Evaluate reconstruction error (MSE)
    mse = np.mean((autoencoder.predict(X_test) - y_test) ** 2)
    print(f"Reconstruction MSE: {mse}")
    # Optionally : keep track of the MSE

    return [autoencoder.coefs_, autoencoder.intercepts_]


def train_autoencoder(X_train,X_test,y_train,y_test, parameters, max_iter):
    warnings.simplefilter("ignore", ConvergenceWarning)
    new_model = MLPRegressor(hidden_layer_sizes=(10, 6, 10),  # Encoder: N → 10 → 6 → 10 → N
                            activation='relu',
                            solver='adam',
                            max_iter=max_iter,
                            random_state=42)

    new_model.coefs_ = parameters[0]  # Copy weight matrices
    new_model.intercepts_ = parameters[1]  # Copy biases

    new_model.fit(X_train, y_train)

    mse = np.mean((new_model.predict(X_test) - y_test) ** 2)
    print(f"Reconstruction MSE: {mse}")

    return [new_model.coefs_, new_model.intercepts_]