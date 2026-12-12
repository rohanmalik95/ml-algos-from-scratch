import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


data= pd.read_csv("./datascience/datasets/SocialNetworkAds.csv")
