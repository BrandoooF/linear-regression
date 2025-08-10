import numpy as np

class LinearRegressionSample:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weight = 0.0
        self.bias = 0.0

    def train(self, x, y):
        n = len(x)
        for i in range(self.n_iterations):
            y_pred = self.weight * x + self.bias
            error = y_pred - y  # use (pred - target), mathematically consistent

            dw = (2/n) * np.dot(error, x)
            db = (2/n) * np.sum(error)

            self.weight -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            if i % 100 == 0:
                mse = np.mean(error**2)
                print(f"Step {i}: weight={self.weight:.4f}, bias={self.bias:.4f}, MSE={mse:.4f}")

    def predict(self, x):
        return self.weight * x + self.bias

if __name__ == "__main__":
    data = np.array([1, 2, 3, 4, 5, 6, 7])
    target = np.array([3, 5, 7, 9, 11, 13, 15])

    train_x = np.array([2, 3, 4, 5, 6])

    model = LinearRegression(learning_rate=0.01, n_iterations=1000)
    model.train(data, target)

    prediction = model.predict(train_x)
    print("Predicted:", prediction)
