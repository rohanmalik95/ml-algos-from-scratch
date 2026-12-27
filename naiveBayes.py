import numpy as np

class naiveBayes:
    def fit(self, trainX, trainy):
        '''
        This funciton will be used for training purpose only.
        The function will use the training data to learn the mean for diff class for each feature and also the variance for each feature for each class present in train y. 
        The function will also lean the prior terms from the training data.
        '''
        n_classes= np.unique(trainy)
        n_features= trainX.shape[1]
        self.classes= np.unique(trainy)
        self.means= np.zeros((n_classes.size, n_features))
        self.variances= np.zeros((n_classes.size, n_features))
        self.priors= np.zeros(n_classes.size)
        '''
        self.means, self.variances are matrices where each of the row denotes a class in the trainy and the column denotes the diff features present in the trainX dataset.
        self.priors is a 1D numpy array where each position represents the probability of each class in the trainy
        '''
        for idx, k in enumerate(n_classes):
            '''
            enumerate returns two values, one is the position of the element which we are capturing in the variable idx and the other one is the value of the element in the n_classes array.
            '''
            self.means[idx, :]= np.mean(trainX[trainy==k, :], axis= 0)
            '''
            We are first filtering out the trainX dataset, keeping only those rows where the trainy == k. And then for the resulting dataset, we are calculating the mean of each of the feature and saving it in the self.mean numpy array at the position idx.
            '''
            self.variances[idx, :]= np.var(trainX[trainy==k, :], axis= 0)
            '''
            Explaination is the same as that of means.
            '''
            self.priors[idx]= trainy[trainy==k].size/trainX.shape[0]
            '''
            self.prior is a 1D array,and the rest of the explaination is the same.
            We are filtering out the trainy array for elements where trainy == k and then dividing it with the entire number of samples in the trainX dataset to get the probability of the class k in the dataset.
            '''
            #That is all the learning we need from the trainX dataset

    def log_gaussian(self, X):
        #We will use the function to create a numpy array where each of the row represents one sample from the X dataset and the column represents the diff class we have in the dataset.And the value will be the probability of that sample given the class or X/Ck.
        self.log_probs= np.zeros((X.shape[0], self.classes.size))

        for i in range(X.shape[0]):
            for j in range(self.classes.size):
                prob= -0.5*(np.log(2*np.pi*self.variances[j, :]) + ((X[i,:] - self.means[j, :])**2/self.variances[j, :]))
                self.log_probs[i, j]= np.sum(prob)
        return self.log_probs


    def predict(self, testX):
        #We will the use this fn to give the predictions
        prob_table= self.log_gaussian(testX)
        priors= np.log(self.priors)
        score= prob_table + priors
        '''
        In this score numpy array, each row represents an input sample and the column represent the classes.
        Each value represent the prob X/Ck.
        Now we will filter this table and get the class with the highest score for each sample
        '''
        ans_pos= np.array([])
        answer= np.array([])
        ans_pos= np.argmax(score, axis= 1)
        '''
        The ans_pos contains only the position of the best class, to get the acutal class on that position we need to filter the self.classes variable for each row in teh ans_pos
        '''
        answer= self.classes[ans_pos]
        return answer


        

