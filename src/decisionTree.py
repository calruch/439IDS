#!/usr/bin/env python3

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os

MODEL_PATH = "models/decisionTreeModel.joblib"
FEATURES_PATH = "models/decisionTreeFeatures.joblib"

class DecisionTreeModel:
    def __init__(self):
        """
        Initializes the Decision Tree model. 
        """
        # We use 'entropy' to measure the quality of splits 
        self.model = DecisionTreeClassifier(criterion='entropy', random_state=42)
        
        # Initialize feature_columns to None - will be used to ensure the exact same features are used in testing
        self.featureColumns = None

    def fit(self, X_train, y_train):
        # Trains the decision tree model on the provided training data.
        self.model.fit(X_train, y_train)

    def predict(self, X_test):

        # Makes predictions using the trained tree.

        return self.model.predict(X_test)

    def evaluate(self, y, y_pred):
        # Evaluates the model's performance using accuracy, precision, recall, and F1 score.
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, zero_division=0)
        recall = recall_score(y, y_pred, zero_division=0)
        f1 = f1_score(y, y_pred, zero_division=0)
        return accuracy, precision, recall, f1
    
    def saveModel(self):

        # Saves the decision tree model and its feature structure to a .joblib file.
        # Ensure the 'models' directory exists before saving
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(self.model, MODEL_PATH)
        joblib.dump(self.featureColumns, FEATURES_PATH)
    
    def loadModel(self):

        # Loads the model and features from the .joblib file.
        self.model = joblib.load(MODEL_PATH)
        self.featureColumns = joblib.load(FEATURES_PATH)

    def preprocessTrainData(self, data):
       
        data = data.dropna()
        
        # Keep exact parity with the Logistic Regression script
        columnsDrop = ["FLOW_ID", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "FIRST_SWITCHED", "LAST_SWITCHED", "ANALYSIS_TIMESTAMP", "ID", "ANOMALY", "ALERT"]
        
        # Only drop columns that actually exist in this specific dataset to avoid KeyErrors
        columnsDrop = [col for col in columnsDrop if col in data.columns]  # Fixed: was 'columns_to_drop'

        Xtrain = data.drop(columns=columnsDrop)
        Xtrain = pd.get_dummies(Xtrain)
        
        ytrain = data["ANOMALY"]

        # Save feature columns to force test data to match
        self.featureColumns = Xtrain.columns.tolist()

        return Xtrain, ytrain
    
    def preprocessTestData(self, data):
        
        # Preprocesses the test data to match the exact dimensional structure of the training data.

        data = data.dropna()

        columnsDrop = ["FLOW_ID", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "FIRST_SWITCHED", "LAST_SWITCHED", "ANALYSIS_TIMESTAMP", "ID", "ANOMALY"]
        columnsDrop = [col for col in columnsDrop if col in data.columns]

        Xtest = data.drop(columns=columnsDrop)
        Xtest = pd.get_dummies(Xtest)

        # Reindex ensures the test set has the exact same dummy columns as the training set
        Xtest = Xtest.reindex(columns=self.featureColumns, fill_value=0)
        
        ytest = data["ANOMALY"]

        return Xtest, ytest


def main():
    dt_model = DecisionTreeModel()

    print("Loading datasets...")
    trainData = pd.read_csv("data/train_net.csv")
    testData = pd.read_csv("data/test_net.csv")

    print("Preprocessing data...")
    Xtrain, ytrain = dt_model.preprocessTrainData(trainData)
    Xtest, ytest = dt_model.preprocessTestData(testData)
    
    print("Training Decision Tree model...")
    dt_model.fit(Xtrain, ytrain)

    print("Evaluating model...")
    y_pred = dt_model.predict(Xtest)

    accuracy, precision, recall, f1 = dt_model.evaluate(ytest, y_pred)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("Exporting model to joblib...")
    dt_model.saveModel()
    print("Done!")

if __name__ == "__main__":
    main()