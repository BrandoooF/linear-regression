from typing import Optional
import numpy as np

class LinearRegression:

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000):
        # hyperparameters - controlled by external factors, in this case the human
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations

        # parameters - learned by model
        self.weight = 0.0
        self.bias = 0.0

    def train(self, x: np.ndarray, y: np.ndarray, n_iterations: Optional[int]=None) -> None:

        if x.shape != y.shape:
            raise ValueError(f"Shape mismatch: x.shape = {x.shape}, y.shape = {y.shape}")
        
        n = len(x)

        if n_iterations is None:
            n_iterations = self.n_iterations

        for _ in range(n_iterations):

            # start with y=mx+b
            y_pred = self.weight * x + self.bias
            error = y_pred - y

            # regress with MSE
            dw = (2/n) * np.dot(error, x)
            db = (2/n) * np.sum(error)

            self.weight -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict(self, data: np.ndarray) -> np.ndarray:
        pred = self.weight * data + self.bias
        return pred
    