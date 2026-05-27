import logRegression
import pandas as pd

def main():
    
    trainData = pd.read_csv("data/train_net.csv")
    testData = pd.read_csv("data/test_net.csv")
    logRModel = logRegression.LogisticRegressionModel()

if __name__ == "__main__":
    main()