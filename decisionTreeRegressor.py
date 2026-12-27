import numpy as np
import pandas as pd


class Node:
    def __init__(self, feature= None, threshold= None, left= None, right= None, value= None):
        #Case when the node is a parent node
        self.feature= feature
        self.threshold= threshold
        self.left= left
        self.right= right

        #Case when the node is a leaf node
        self.value= value


class decisionTreeRegressor:
    def __init__(self, max_depth= 2, min_node_len= 2):
        self.max_depth= max_depth
        self.min_node_len= min_node_len

    def mse(self, y):
        #This will calculate the MSE for the given target variable
        error= (y - np.mean(y))**2
        mse= np.mean(error)
        return mse

    def best_split(self, X, y):
        best_mse= float("inf")
        best_feature= None
        best_threshold= None

        for feature in range(X.shape[1]):
            values= np.unique(X[:, feature])
            thresholds= (values[:-1] + values[1:])/2
            for threshold in thresholds:
                left_mask= X[:, feature] <= threshold
                right_mask= X[:, feature] > threshold

                y_left= y[left_mask]
                y_right= y[right_mask]

                if y_left.size == 0 or y_right.size ==0:
                    continue

                avg_mse= y_left.size*self.mse(y_left)/y.size+ y_right.size*self.mse(y_right)/y.size

                if avg_mse < best_mse:
                    best_mse= avg_mse
                    best_feature= feature
                    best_threshold= threshold

        return best_feature, best_threshold

    def build_tree(self, X, y, depth= 0):
        mean_y= np.mean(y)

        if self.mse(y)== 0 or depth >= self.max_depth or y.size <= self.min_node_len:
            return Node(value= mean_y)

        feature, threshold= self.best_split(X, y)

        if feature is None:
            return Node(value = mean_y)

        left_mask= X[:, feature] <= threshold
        right_mask= X[:, feature] > threshold

        left_y= y[left_mask]
        right_y= y[right_mask]

        left_X= X[left_mask, :]
        right_X= X[right_mask, :]

        left_child= self.build_tree(left_X, left_y, depth +1)
        right_child= self.build_tree(right_X, right_y, depth + 1)

        return Node(feature= feature, threshold= threshold, left= left_child, right= right_child)

    def fit(self, trainX, trainy):
        self.root= self.build_tree(trainX, trainy, depth= 0)

    def predict_one(self, sample, node):
        if node.value is not None:
            return node.value
        feature, threshold= node.feature, node.threshold

        if sample[feature] <= threshold:
            return self.predict_one(sample, node.left)
        return self.predict_one(sample, node.right)
    
    def predict(self, testX):
        return np.array([self.predict_one(testX[i, :], self.root) for i in range(testX.shape[0])])












