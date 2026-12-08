import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

#Dataset to test the linear regression implementation
#It contains one feature called cgpa and the targe variable called package
data= pd.read_csv("./datascience/datasets/placement.csv")
X= data["cgpa"].values
y= data["package"].values

class CustomLinearRegression:
    def __init__(self, trainX, trainy):
        self.trainX = trainX
        self.trainy= trainy

    def fit(self):
        numerator= 0
        denominator= 0
        for i in range(len(self.trainX)):
            numerator=numerator+((self.trainX[i] - self.trainX.mean())*(self.trainy[i] - self.trainy.mean()))
            denominator= denominator + (self.trainX[i] - self.trainX.mean())**2
        self.w= numerator/denominator
        self.b= self.trainy.mean() - self.w*self.trainX.mean()

    def predict(self, testX):
        self.testX= testX
        prediction= self.w*testX + self.b
        return prediction, self.w, self.b


#Comparing the OLS implemenation above with the LinearRegression class in sklearn
trainX,testX,trainy,testy=train_test_split(X, y, test_size= 0.2, random_state=42)

#Custom LR
custom_lr= CustomLinearRegression(trainX, trainy)
custom_lr.fit()
custom_pred, custom_w, custom_b= custom_lr.predict(testX)
error= mean_absolute_error(testy, custom_pred)
print(f"Error in custom LR: {error}")
print(f"Coef w:{custom_w}, intercept b: {custom_b}")

#LinearRegression Class
lr= LinearRegression()
lr.fit(trainX.reshape(-1, 1), trainy)
pred_y= lr.predict(testX.reshape(-1, 1))
error= mean_absolute_error(testy, pred_y)
print(f"Error in LR class: {error}")
print(f"LR Class Coef w: {lr.coef_[0]}, intercept: {lr.intercept_}")


