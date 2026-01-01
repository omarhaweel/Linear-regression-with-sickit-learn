import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from lab_utils_multi import load_house_data
from lab_utils_common import dlc
np.set_printoptions(precision=2)
plt.style.use('./deeplearning.mplstyle')


"""
The SGDRegressor class is a linear regression model that uses stochastic gradient descent to fit the model to the data.
The StandardScaler class is a z-score normalization class that scales the data to have a mean of 0 and a standard deviation of 1.
"""

X_train, y_train = load_house_data()
X_features = ['size(sqft)','bedrooms','floors','age']

# define the z-score scaler from sklearn
scaler = StandardScaler()

X_norm = scaler.fit_transform(X_train)
print(f"peak to Peak range by column in Raw   X:{np.ptp(X_train,axis=0)}")
print(f"peak to Peak range by column in Normalized X:{np.ptp(X_norm,axis=0)}")

# create the regression model
sgdr = SGDRegressor(max_iter=1000)
sgdr.fit(X_norm, y_train)
print(sgdr)
print(f"number of iterations completed: {sgdr.n_iter_}, number of weight updates: {sgdr.t_}")

b_norm = sgdr.intercept_
w_norm = sgdr.coef_
# The models has predicted w and b for the normalized data
print(f"model parameters:                   w: {w_norm}, b:{b_norm}")

# making predictions
y_pred_sgd = sgdr.predict(X_norm)
y_pred = np.dot(X_norm, w_norm) + b_norm

print(f"prediction using np.dot() and sgdr.predict match: {(y_pred == y_pred_sgd).all()}")
print(f"Prediction on training set:\n{y_pred[:4]}")
print(f"Target values \n{y_train[:4]}")

#  plot predictions and targets vs original features

# split the figure with vertical line 
fig,ax=plt.subplots(1,4,figsize=(12,3),sharey=True)
for i in range (len(ax)):
    ax[i].scatter(X_norm[:,i],y_train, label = 'target', color="blue")
    ax[i].set_xlabel(X_features[i]) 
    ax[i].scatter(X_norm[:,i],y_pred_sgd,color="red", label = 'predict')
ax[0].set_ylabel("Price"); ax[0].legend();
ax[0].axvline(x=0, color='black', linestyle='--', linewidth=1)
fig.suptitle("target versus prediction using z-score normalized model")
plt.show()

# predict this example
x_house = np.array([1200, 3, 1, 40]).reshape(-1,4)
x_house_norm = scaler.transform(x_house)
y_pred_house = sgdr.predict(x_house_norm)
print(f"prediction for a house with 1200 sqft, 3 bedrooms, 1 floor, 40 years old = ${y_pred_house[0]:0.2f}")