import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.datasets import load_diabetes

X, y= load_diabetes(return_X_y= True)
trainX,testX,trainy,testy= train_test_split(X,y,test_size=0.2,random_state=42)

class GradientDescent:
    def __init__(self, trainX, trainy, w, b, alpha, iters):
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
            self.w= self.w - self.alpha*dj_dw
            self.b= self.b - self.alpha*dj_db
            print(f"Error: {error}")
        print(f"Final w : {self.w}, b: {self.b}")
        return self.w, self.b
    
    def gradient(self):
        dj_dw= np.array([])
        dj_db= 0

        #Calculating the 'w' parameter list
        for weight in range(self.trainX.shape[1]):
            sum_error= 0
            for row in range(self.trainX.shape[0]):
                yhat= 0
                for col in range(self.trainX.shape[1]):
                    yhat= yhat + self.w[col]*self.trainX[row, col]
                error= (yhat + self.b - self.trainy[row])*self.trainX[row, weight]
                sum_error= sum_error + error
            dj_dw= np.append(dj_dw, (sum_error*2)/self.trainX.shape[0])

        #Calculating the b param
        sum_error= 0
        for row in range(self.trainX.shape[0]):
            yhat= 0
            for col in range(self.trainX.shape[1]):
                yhat= yhat + self.w[col]*self.trainX[row, col]
            error= yhat + self.b - self.trainy[row]
            sum_error = sum_error + error

        dj_db= (sum_error*2)/self.trainX.shape[0]
        return dj_dw, dj_db

    def loss(self):
        sum_error= 0
        for row in range(self.trainX.shape[0]):
            yhat= 0
            for col in range(self.trainX.shape[1]):
                yhat= yhat + self.w[col]*self.trainX[row, col]
            error= (yhat + self.b - self.trainy[row])**2
            sum_error= sum_error + error
        return (sum_error)/(self.trainX.shape[0])
    
    def predict(self, testX):
        answer= np.array([])
        for row in range(testX.shape[0]):
            yhat= 0
            for col in range(testX.shape[1]):
                yhat= yhat + self.w[col]*testX[row, col]
            yhat_with_b= yhat + self.b
            answer= np.append(answer, yhat_with_b)
        return answer.reshape(-1, 1)


init_w= np.array([0 for i in range(trainX.shape[1])])
init_b= 0

obj= GradientDescent(trainX, trainy, init_w, init_b, 0.01, 4000)
obj.fit()
pred_y= obj.predict(testX)
print(f"MAE : {mean_absolute_error(testy, pred_y)}")

lr= LinearRegression()
lr.fit(trainX, trainy)
pred_y= lr.predict(testX)
print(f"Final W is :{lr.coef_}, b: {lr.intercept_}")
print(f"MAE :{mean_absolute_error(testy, pred_y)}")
