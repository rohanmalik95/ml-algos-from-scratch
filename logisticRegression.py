import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data= pd.read_csv("./datascience/datasets/placement1.csv")
X= data.copy()
X= X.drop("placed", axis= 1)
X= X.values
y= data["placed"].values
#or X= data[["cgpa", "placement_exam_marks"]] or X= data.loc[:, ["cgpa", "placement_exam_marks"]]

trainX, testX, trainy, testy= train_test_split(X,y,test_size=0.2, random_state=42)
w_init= np.array([1 for i in range(trainX.shape[1])])
b_init= 0

class CustomLogisticRegression:
    def __init__(self, trainX, trainy, alpha, iters, w, b):
        self.w= w
        self.b= b
        self.alpha= alpha
        self.iters= iters
        self.trainX= trainX
        self.trainy= trainy

    def fit(self):
        for i in range(self.iters):
            dj_dw, dj_db= self.gradient()
            error= self.loss()
            self.w= self.w - self.alpha*dj_dw
            self.b= self.b - self.alpha*dj_db
        print(f"Final error: {error}, w:{self.w}, b: {self.b}")

    def gradient(self):
        dj_dw= np.array([])
        dj_db= 0
        for weight in range(self.trainX.shape[1]):
            sum_error= 0
            for row in range(self.trainX.shape[0]):
                yhat_without_b= 0
                for col in range(self.trainX.shape[1]):
                    yhat_without_b= yhat_without_b + self.trainX[row, col]*self.w[col]
                yhat= yhat_without_b + self.b
                error= self.sigmoid_value(yhat) - self.trainy[row]
                sum_error= sum_error + error*self.trainX[row, weight]
            dj_dw= np.append(dj_dw, sum_error/self.trainX.shape[0])

         #Calculating the b parameter
        sum_error= 0
        for row in range(self.trainX.shape[0]):
            yhat_without_b= 0
            for col in range(self.trainX.shape[1]):
                yhat_without_b= yhat_without_b + self.trainX[row,col]*self.w[col]
            yhat= yhat_without_b + self.b
            error= self.sigmoid_value(yhat)- self.trainy[row]
            sum_error = sum_error + error
        dj_db= sum_error/self.trainX.shape[0]

        return dj_dw, dj_db

    def loss(self):
        sum_error= 0
        for row in range(self.trainX.shape[0]):
            yhat_without_b= 0
            for col in range(self.trainX.shape[1]):
                yhat_without_b=yhat_without_b+self.trainX[row, col]*self.w[col]
            yhat= yhat_without_b + self.b
            sigmoid= self.sigmoid_value(yhat)
            error= self.trainy[row]*np.log(sigmoid) + (1-self.trainy[row])*np.log(1- sigmoid)
            sum_error= sum_error + error
        return -sum_error/self.trainX.shape[0]

    def sigmoid_value(self, z):
        return 1/(1 + np.exp(-z))

    def predict(self, testX):
        answer= np.array([])
        for row in range(testX.shape[0]):
            yhat_without_b= 0
            for col in range(testX.shape[1]):
                yhat_without_b=yhat_without_b+testX[row, col]*self.w[col]
            yhat= yhat_without_b + self.b
            answer= np.append(answer, self.sigmoid_value(yhat))
        return answer.reshape(-1, 1)


obj= CustomLogisticRegression(trainX, trainy, 0.01, 4000, w_init, b_init)
obj.fit()
pred_y= obj.predict(testX)
print(f"MAE: {mean_absolute_error(testy, predy)}")

#Sklearn class
lr= LogisticRegression()
lr.fit(trainX, trainy)
pred_y= lr.predict(testX)
print(f"w: {lr.coef_}, b:{lr.intercept_}")
print(f"MAE: {mean_absolute_error(testy, pred_y)}")
