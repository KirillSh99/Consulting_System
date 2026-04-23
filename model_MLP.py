import numpy as np


class ConsultingMLP:
    def __init__(self, feature_vector):
        self.feature_vector = np.array(feature_vector)
        self.W1 = np.load('W1.npy')
        self.W2 = np.load('W2.npy')

    @staticmethod
    def leaky_relu(x, alpha=0.01):
        return np.where(x > 0, x, alpha * x)

    def forward(self, X):
        hidden_layer_input = np.dot(X, self.W1)
        hidden_layer_output = ConsultingMLP.leaky_relu(hidden_layer_input)
        output = np.dot(hidden_layer_output, self.W2)
        return output

    def get_result(self):
        x_input = self.feature_vector.reshape(1, -1)
        y_pred = self.forward(x_input / 2.0)

        result = np.clip(y_pred * 100, 0, 100)

        return result.flatten()
