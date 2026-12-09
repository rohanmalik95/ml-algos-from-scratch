import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes

X, y= load_diabetes(return_X_y= True)
X_o= X.copy()
X= np.insert(X, 0, 1, axis= 1)

trainX,testX,trainy,testy=train_test_split(X,y,test_size=0.2,random_state= 42)
trainX_o,testX_o,trainy_o,testy_o= train_test_split(X_o,y, test_size=0.2,random_state=42)

class MultiLinReg:
    def __init__(self, trainX, trainy):
        self.trainX= trainX
        self.trainy= trainy

    def fit(self):
        self.beta_matrix = np.linalg.inv(self.trainX.T@self.trainX)@self.trainX.T@self.trainy
        self.b= self.beta_matrix[0]
        self.w= self.beta_matrix[1:]

    def predict(self, testX):
        self.testX= testX
        return self.testX@self.beta_matrix , self.w, self.b


# Comparing the sklearn class and the above OLS Implementation
#1. Sklearn class
mlr= LinearRegression()
mlr.fit(trainX_o, trainy_o)
pred_y= mlr.predict(testX_o)
print(f"MAE for sklearn class: {mean_absolute_error(testy, pred_y)}")
print(f"b: {mlr.intercept_}, w:{mlr.coef_}")

print(f"------------------")
#2. Custom Class
cust_ml= MultiLinReg(trainX, trainy)
cust_ml.fit()
pred_y_cust, w, b= cust_ml.predict(testX)
print(f"MAE for custom class: {mean_absolute_error(testy, pred_y_cust)}")
print(f"b: {b}, w:{w}")


