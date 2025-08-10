from app.linear_regression import LinearRegression
from app.linear_regression_sample import LinearRegressionSample

import numpy as np

if __name__ == "__main__":

    # data
    data = np.array([1, 2, 3, 4, 5, 6, 7])
    target = np.array([3, 5, 7, 9, 11, 13, 15])

    train_x = np.array([2, 3, 4, 5, 6])

    linear_regression = LinearRegression()

    linear_regression.train(data, target)

    prediction = linear_regression.predict(train_x)
    print(prediction)

