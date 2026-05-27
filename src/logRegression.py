#!/usr/bin/env python3

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
import joblib


MODELPATH = "models/logisticRegressionModel.pkl"
FEATURESPATH = "models/logisticRegressionFeatures.pkl"
class LogisticRegressionModel:
    def __init__(self):
        """
        This will initialize the logistic regression model with specified parameters.
        max iterations is set to 1000 to make sure this converges - netflow is huge and may take a lot of iterations to converge.
        random_state is set to 42 to ensure reproducibility of results.
        """
        # Set up the logistic regression model
        self.model = LogisticRegression(max_iter=1000, random_state=42)
        self.scaler = StandardScaler()

        # Initialize feature_columns to None - will be used to ensure the same features are used
        self.featureColumns = None

    def fit(self, X_train, y_train):
        """
        This will fit the logistic regression model to the training data.
        """
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        """
        This will make predictions using the logistic regression model.
        """
        return self.model.predict(X_test)

    def evaluate(self, y, y_pred):
        """
        This will evaluate the logistic regression model using accuracy, precision, recall, and F1 score.
        """
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        return accuracy, precision, recall, f1
    
    def saveModel(self):
        """
        This will save the logistic regression model to a file.
        """
        joblib.dump(self.model, MODELPATH)
        joblib.dump(self.featureColumns, FEATURESPATH)
    
    def loadModel(self):
        """
        This will load the logistic regression model from a file.
        """
        self.model = joblib.load(MODELPATH)
        self.featureColumns = joblib.load(FEATURESPATH)

    def preprocessTrainData(self, data):
        """
        This will preprocess the data by dropping the label column and returning the features and labels separately.
        """

        # This will drop any rows with missing values in the data.
        data = data.dropna()
        
        # Below is a list of the columns to drop from the training data.
        columnsDrop=["FLOW_ID","IPV4_SRC_ADDR","IPV4_DST_ADDR","FIRST_SWITCHED","LAST_SWITCHED","ANALYSIS_TIMESTAMP","ID","ANOMALY", "ALERT"]

        # This will drop the columns specified in columnsDrop from the data and store it into the x training data.
        Xtrain = data.drop(columns=columnsDrop)

        # This will convert the categorical features in the x training data into values.
        Xtrain = pd.get_dummies(Xtrain)

        # This will store the label column into the y training data.
        ytrain = data["ANOMALY"]

        # This will save the feature columns to use in the test data preprocessing (ensures the same features are used).
        self.featureColumns = Xtrain.columns.tolist()

        # This will normalize the training attributes
        Xtrain = self.scaler.fit_transform(Xtrain)

        return Xtrain, ytrain
    
    def preprocessTestData(self, data):
        """
        This will preprocess the data by dropping the label column and returning the features and labels separately.
        """

        # This will drop any rows with missing values in the data.
        data = data.dropna()

        # Below is a list of the columns to drop from the test data.
        columnsDrop=["FLOW_ID","IPV4_SRC_ADDR","IPV4_DST_ADDR","FIRST_SWITCHED","LAST_SWITCHED","ANALYSIS_TIMESTAMP","ID","ANOMALY"]

        # This will drop the columns specified in columnsDrop from the data.
        Xtest = data.drop(columns=columnsDrop)

        # This will convert the categorical features in the x test data into values.
        Xtest = pd.get_dummies(Xtest)

        # This will make sure all of the test data has the same features as the training data by reindexing to the same feature columns
        Xtest = Xtest.reindex(columns=self.featureColumns, fill_value=0)
        
        # This will normalize the test attributes
        Xtest = self.scaler.transform(Xtest)

        # This will store the label column into the y test data.
        ytest = data["ANOMALY"]

        return Xtest, ytest


def main():
    logRegM = LogisticRegressionModel()

    trainData = pd.read_csv("data/train_net.csv")
    testData = pd.read_csv("data/test_net.csv")

    Xtrain, ytrain = logRegM.preprocessTrainData(trainData)
    Xtest, ytest = logRegM.preprocessTestData(testData)
    
    logRegM.fit(Xtrain, ytrain)

    y_pred = logRegM.predict(Xtest)


    accuracy, precision, recall, f1 = logRegM.evaluate(ytest, y_pred)
    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1 Score: {f1}")

    logRegM.saveModel()

if __name__ == "__main__":
    main()