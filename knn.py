import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

rng= np.random.default_rng(42)

model= KNeighborsClassifier(n_neighbors= 5)

print("Running KNN")
data= pd.read_csv("./datascience/datasets/SocialNetworkAds.csv")
X= data.iloc[:, 2:4].values
y= data.iloc[:, 4].values

trainX, testX, trainy, testy= train_test_split(X, y, test_size=0.2, random_state=42)
class knnClassifier:
    def __init__(self, trainX, trainy, k):
        self.k= k
        self.trainX= trainX
        self.trainy= trainy

    def predict(self, testX):
        #This is the main list of dictionaries
        #'i'th dictionary in the master_list represents the distances of the ith testX from all the examples in the trainX
        # In the 'i'th dictionary, the key are the positions of the trainX and the value is the distance between the 'i'th example and the training example on that specific index position in the trainX set
        master_list= []
        for i in range(testX.shape[0]):
            temp_dict= {}
            for row in range(self.trainX.shape[0]):
                dist= 0
                for col in range(self.trainX.shape[1]):
                    dist= dist+((testX[i, col] - self.trainX[row, col])**2)
                dist= dist**(1/2)
                temp_dict[row]= dist
            master_list.append(temp_dict)
        y_hat= self.classify(master_list)
        return y_hat.reshape(-1, 1)

    def classify(self, main_list):
        #This function will sort the list and also for each element in the master_list return a prediction based on the number of examples(k)
        #The loop below sorts each of the dict in ascending order and then slices them from 0th element to the k'th element
        for i in range(len(main_list)):
            main_list[i]= dict(sorted(main_list[i].items(), key= lambda x: x[1])[:self.k])
        #After sorting, for each element in the main_list, we need to give classificaion
        predictions= np.array([])
        for i in range(len(main_list)):
            temp= np.array([])
            for key in main_list[i].keys():
                temp= np.append(temp, self.trainy[key])
            v, c= np.unique(temp, return_counts= True)
            predictions= np.append(predictions, v[np.where(c == np.max(c))][0])
        return predictions

obj= knnClassifier(trainX, trainy, 5)
pred_y= obj.predict(testX)
print(pred_y.shape)
#Comparing the accuracy score of custom imp. and sklean class
acc= accuracy_score(pred_y, testy)
print(f"Accuracy Custom: {acc*100}")


model.fit(trainX, trainy)
pred_y= model.predict(testX)
print(f"Accuracy SKlearn: {accuracy_score(pred_y, testy)*100}")
