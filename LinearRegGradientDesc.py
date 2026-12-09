#Below is an implementation of batch gradient descent for simple lineare regression
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

data= pd.read_csv("./datascience/datasets/placement.csv")
X= data["cgpa"].values
y= data["package"].values

trainX,testX,trainy,testy= train_test_split(X, y, test_size=0.2, random_state=42)

class GradientDescBasic:
    def __init__(self, trainX, trainy, iterations, w, b, alpha):
        self.iterations= iterations
        self.w= w
        self.b= b
        self.trainX= trainX
        self.trainy = trainy
        self.alpha = alpha

    def fit(self):
        for i in range(self.iterations):
            dj_dw, dj_db= self.gradient()
            self.loss()
            self.w = self.w - self.alpha*dj_dw
            self.b= self.b - self.alpha*dj_db
        print(f"Final w:{self.w}, b:{self.b}")

    def gradient(self):
        dj_db= 0
        dj_dw= 0
        sum_errors= 0
        for i in range(self.trainX.shape[0]):
            yhat= self.w*self.trainX[i] + self.b
            error = yhat - self.trainy[i]
            dj_dw = dj_dw + error*self.trainX[i]
            sum_errors= sum_errors + error
        dj_dw= (dj_dw*2)/len(self.trainX)
        dj_db= (sum_errors*2)/len(self.trainX)
        return dj_dw, dj_db

    def loss(self):
        error= 0
        for i in range(len(self.trainX)):
            y_hat= self.trainX[i]*self.w + self.b
            error= error + (y_hat - self.trainy[i])**2
        return error/len(self.trainX)

    def predict(self, testX):
        self.testX= testX
        return self.testX*self.w + self.b


#Comparing the MAE, w and b parameters for the sklearn class and custom implementation
ob= GradientDescBasic(trainX, trainy, 8000, 0, 0, 0.01)
ob.fit()
pred_y= ob.predict(testX)
print(f"MAE for Custom: {mean_absolute_error(testy, pred_y)}")

lr= LinearRegression()
lr.fit(trainX.reshape(-1, 1), trainy.reshape(-1, 1))
pred_y=lr.predict(testX.reshape(-1, 1))
print(f"Class w : {lr.coef_[0][0]}, b: {lr.intercept_[0]}")
print(f"Class MAE : {mean_absolute_error(testy, pred_y)}")
