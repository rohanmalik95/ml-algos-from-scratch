import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import random

X,y= load_diabetes(return_X_y= True)

trainX,testX,trainy,testy= train_test_split(X,y,test_size=0.2,random_state=42)

w_init= np.array([1 for i in range(trainX.shape[1])])
b_init= 0

class GradientDesc:
    def __init__(self, trainX, trainy, alpha, iters, w, b):
        self.w= w
        self.b= b
        self.trainX= trainX
        self.trainy= trainy
        self.alpha= alpha
        self.iters= iters

    def fit(self):
        for i in range(self.iters):
            dj_dw, dj_db= self.gradient()
            error= self.loss()
            print(f"Error: {error}")
            self.w= self.w - self.alpha*dj_dw
            self.b= self.b - self.alpha*dj_db
        print(f"Final W: {self.w}, b: {self.b}")

    def gradient(self):
        random_row= random.randint(0, self.trainX.shape[0]-1)
        dj_dw= np.array([])
        dj_db= 0
        for weight in range(self.trainX.shape[1]):
            yhat= 0
            for col in range(self.trainX.shape[1]):
                yhat= yhat + self.trainX[random_row, col]*self.w[col]
            error= yhat + self.b - self.trainy[random_row]
            dj_db= 2*error
            dj_dw= np.append(dj_dw, 2*error*self.trainX[random_row, weight])
        return dj_dw, dj_db

    def loss(self):
        sum_error= 0
        for row in range(self.trainX.shape[0]):
            yhat_without_b= 0
            for col in range(self.trainX.shape[1]):
                yhat_without_b=yhat_without_b+(self.trainX[row, col]*self.w[col])
            yhat_with_b= yhat_without_b + self.b
            error= yhat_with_b-self.trainy[row]
            sum_error= sum_error + error**2
        return sum_error/self.trainX.shape[0]

    def predict(self, testX):
        answer= np.array([])
        for row in range(testX.shape[0]):
            yhat_without_b= 0
            for col in range(testX.shape[1]):
                yhat_without_b= yhat_without_b + testX[row, col]*self.w[col]
            yhat_with_b= yhat_without_b + self.b
            answer= np.append(answer, yhat_with_b)
        return answer.reshape(-1,1)


lr= GradientDesc(trainX, trainy, 0.01, 4000, w_init, b_init)
lr.fit()
pred_y= lr.predict(testX)
print(f"MAE is :{mean_absolute_error(testy, pred_y)}")

#Using sklearn class
lr= LinearRegression()
lr.fit(trainX, trainy)
pred_y= lr.predict(testX)
print(f"Sklearn w:{lr.coef_}, b: {lr.intercept_}")
print(f"MAE is :{mean_absolute_error(testy, pred_y)}")
