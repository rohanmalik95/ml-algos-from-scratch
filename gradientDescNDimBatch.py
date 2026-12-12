import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import random

X,y= load_diabetes(return_X_y= True)
X= X[:X.shape[0]-42, :]
y= y[:400]
print(f"Total rows in data: {X.shape[0]}")

trainX,testX,trainy,testy= train_test_split(X,y,test_size=0.2,random_state=42)
print(f"Total rows in trainX: {trainX.shape[0]}")
print(f"Total rows in testX: {testX.shape[0]}")


w_init= np.array([1 for i in range(trainX.shape[1])])
b_init= 0


class BatchGradientDescent:
    def __init__(self, trainX, trainy, iters, alpha, w, b, batch_size):
        self.w= w
        self.b = b
        self.trainX= trainX
        self.trainy= trainy
        self.alpha= alpha
        self.iters= iters
        self.batch_size= batch_size

    def fit(self):
        for i in range(0, self.iters):
            dj_dw, dj_db= self.gradient()
            error= self.loss()
            self.w= self.w - self.alpha*dj_dw
            self.b= self.b - self.alpha*dj_db
        print(f"Final error: {error}")
        print(f"FInal W:{self.w}, b: {self.b}")

    def gradient(self):
        dj_dw= np.array([])
        dj_db= 0
        rand_rows=random.sample(range(0, self.trainX.shape[0]), self.batch_size)

        #Calculating the w parameters
        for weight in range(self.trainX.shape[1]):
            temp= 0
            for row in rand_rows:
                yhat_without_b= 0
                for col in range(self.trainX.shape[1]):
                    yhat_without_b= yhat_without_b+self.trainX[row, col]*self.w[col]
                yhat_with_b= yhat_without_b + self.b
                error= yhat_with_b - self.trainy[row]
                temp= temp + error*self.trainX[row, weight]
            dj_dw= np.append(dj_dw, temp*2/self.batch_size)

        #Calculating the b parameter now
        sum_error= 0
        for row in rand_rows:
            yhat_without_b= 0
            for col in range(self.trainX.shape[1]):
                yhat_without_b= yhat_without_b+self.trainX[row, col]*self.w[col]
            yhat_with_b= yhat_without_b + self.b
            error= yhat_with_b - self.trainy[row]
            sum_error= sum_error + error
        dj_db= (sum_error*2)/self.batch_size
        return dj_dw, dj_db

    def loss(self):
        sum_error= 0
        for row in range(self.trainX.shape[0]):
            yhat_without_b= 0
            for col in range(self.trainX.shape[1]):
                yhat_without_b= yhat_without_b + self.trainX[row, col]*self.w[col]
            yhat_with_b= yhat_without_b + self.b
            error= (yhat_with_b - self.trainy[row])**2
            sum_error= sum_error + error
        return sum_error/self.trainX.shape[0]

    def predict(self, testX):
        answer= np.array([])
        for row in range(testX.shape[0]):
            yhat_without_b= 0
            for col in range(testX.shape[1]):
                yhat_without_b= yhat_without_b + testX[row, col]*self.w[col]
            yhat_with_b = yhat_without_b + self.b
            answer= np.append(answer, yhat_with_b)
        print(answer.shape)
        return answer.reshape(-1, 1)

#Comparing the metrics between custom batch grad desc and LinearRegression from Sklearn
#1. Custom Implementation
obj= BatchGradientDescent(trainX,trainy,1000, 0.01, w_init, b_init, 10)
obj.fit()
pred_y= obj.predict(testX)
print(f"MAE is :{mean_absolute_error(testy, pred_y)}")

#2. Sklearn Class
obj= LinearRegression()
obj.fit(trainX, trainy)
pred_y= obj.predict(testX)
print(f"MAE from Sklearn: {mean_absolute_error(testy, pred_y)}")
