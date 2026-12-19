# W: 6*1    X: n*6     f,Y:n*1

import numpy as np

#f(x)  price funtion
def f(W ,X ,b):
    return X@W +b

#cost
def cost(W ,X ,b ,Y):
    dif = f(W,X,b) - Y
    return np.sum(dif**2) / (2*dif.shape[0])

def cost_Wprime(W ,X ,b ,Y):
    dif = f(W,X,b) - Y
    return X.T@dif / dif.shape[0]

def cost_Bprime(W ,X ,b ,Y):
    dif = f(W,X,b) - Y
    return dif / dif.shape[0]

#Gradient Descent
def Gradient(W ,X ,b ,Y ,alpha):
    w_n = W - alpha*cost_Wprime(W ,X ,b ,Y)
    b_n = b - alpha*cost_Bprime(W ,X ,b ,Y)
    return w_n , b_n

#normalize and create array with nimalized featurs
def build_arr(df, features, mu, sigma):
    cols = []
    for col in features:
        one_col = np.array((df[col] - mu[col]) / sigma[col]).reshape(-1, 1)
        cols.append(one_col)
    return np.concatenate(cols, axis=1)

def r2(X ,W ,b ,Y):
    y_pred = f(W ,X ,b)
    r_1 = np.sum((y_pred - Y)**2)
    r_2 = np.sum((Y.mean() - Y)**2)
    return 1 - r_1/r_2