import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

X, y= load_iris(return_X_y= True)
y= y.reshape(-1, 1)
print(X.shape)
print(y.shape)
dataset= np.concat((X, y), axis= 1)
print(dataset.shape)

#Describes the nodes of the decision tree
class Node:
    def __init__(self, feature= None, threshold= None, left= None, right= None, value= None):
        #Below are for decision node
        #The feature which this node refers to. An integer value
        self.feature= feature
        #Value used to divide the data
        self.threshold= threshold
        #Reference to the left child of the node
        self.left= left
        #Reference to the right child of the node
        self.right= right

        #If the node is a leaf node
        #Value of the node if it is a leaf node
        #This is the value, this leaf node predicts
        self.value= value

class decisionTree:
    def __init__(self, min_sample_split= 2, max_depth= 2):

        #Initialise the root of the tree
        self.root= None

        #Stopping condition
        self.max_dept= max_dept
        self.min_sample_split= min_sample_split

        def gini(self, y):
            #This function finds the gini inpurity at any point 
            #We only need to send the target variable and then the gini impurity will be calculated automatically
            values, counts= np.unique(y, return_counts= True)
            probabilities= count/np.sum(counts)
            return 1 - np.sum(probabilities**2)

        def best_split(self, X, y):
            best_gini= float("inf")
            best_feature= None
            best_threshold= None

            for feature in range(X.shape[1]):
                #Finding the unique values in each feature
                unique_values= np.unique(X[:, feature])
                thresholds= (unique_values[:-1] + unique_values[1:])/2

                for threshold in thresholds:
                    #Creating masks from the feature variable
                    left_mast= X[:, feature] <= threshold
                    right_mast= X[:, feature] > threshold

                    #Filtering out the target variable using the masks
                    left_y= y[left_mask]
                    right_y= y[right_mask]

                    #Check if there are valid partitions on both side
                    #If any one has no observations, then we skip that threshold
                    #Both the left and the right child node must never be empty
                    
                    if len(left_y) == 0 or len(right_y) == 0:
                        continue

                    #If both the partitions are valid then find the gini imp
                    weighted_gini= (len(left_y)/len(y)*self.gini(left_y))
                                    +
                                    (len(right_y)/len(y)*self.gini(right_y))

                    #Compare the weigh. gini for the this feature with best_gini
                    #If the new weighted gini is less than best_gini
                    #Update the best_feature and the best_threshold variables
                    if weighted_gini < best_gini:
                        best_gini = weighted_gini
                        best_feature= feature
                        best_threshold= threshold

                    return best_feature, best_threshold

            def build_tree(self, X, y, depth= 0):
                pass
