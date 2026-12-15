import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
import random

X, y= load_iris(return_X_y= True)

trainX,testX,trainy,testy=train_test_split(X,y,test_size= 0.2, random_state=42)

class kMeansClustering:
    def __init__(self, trainX, k, iters):
        self.k= k
        self.trainX= trainX
        self.trainy= trainy
        self.iters= iters

    def generate_centroids(self):
        k_rows= random.sample(range(0, self.trainX.shape[0]), self.k)
        return self.trainX[k_rows, :]

    def fit(self):
        centroids= self.generate_centroids()
        for i in range(self.iters): 
            trainX= self.cal_dist_and_add_label(centroids, self.trainX)
            updated_centroids= self.update_centroids(trainX)
            centroids= updated_centroids
        return trainX

    def update_centroids(self, trainX):
        centroids= []
        values= np.unique(trainX[:, -1])
        for i in values:
            cent= np.mean(trainX[np.where(trainX[:,-1]==i)[0], :trainX.shape[1]-1], axis= 0)
            centroids.append(cent)
        return np.array(centroids)

    def cal_dist_and_add_label(self, centroids, trainX):
        label_list= np.array([])
        for row in range(trainX.shape[0]):
            list_of_distances= np.array([])
            for centroid in range(centroids.shape[0]):
                distance= 0
                for i in range(centroids.shape[1]):
                    distance=distance+(trainX[row, i]-centroids[centroid, i])**2
                list_of_distances= np.append(list_of_distances, distance)
            label_list= np.append(label_list, np.where(list_of_distances==np.min(list_of_distances)))
        label_list= label_list.reshape(-1, 1)
        return np.concat((trainX, label_list), axis= 1)

obj= kMeansClustering(trainX, 4, 1000)
result= obj.fit()
print(result[:, -1])

