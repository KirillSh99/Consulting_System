import numpy as np


def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)


def leaky_relu_derivation(x, alpha=0.01):
    return np.where(x > 0, 1, alpha)


def forward(X, W1, W2):
    hidden_layer_input = np.dot(X, W1)
    hidden_layer_output = leaky_relu(hidden_layer_input)
    output = np.dot(hidden_layer_output, W2)
    return hidden_layer_output, output


def backward(X, y, hidden_layer_input, hidden_layer_output, output, W1, W2, learning_rate):
    error = y - output
    output_layer_adjustments = error

    hidden_layer_error = np.dot(output_layer_adjustments, W2.T)
    hidden_layer_adjustments = hidden_layer_error * leaky_relu_derivation(hidden_layer_output)

    W2 += learning_rate * np.dot(hidden_layer_output.T, output_layer_adjustments)
    W1 += learning_rate * np.dot(X.T, hidden_layer_adjustments)

    return W1, W2


def generate_data(len_num):
    X = np.random.randint(0, 3, size=(len_num, 9))
    y = []

    point_map = [
        [2, 1, 0],
        [2, 1, 0],
        [2, 1, 0],
        [0, 2, 1],
        [0, 2, 1],
        [0, 2, 1],
        [1, 0, 2],
        [1, 0, 2],
        [1, 0, 2]
    ]

    for row in X:
        t1 = 0
        t2 = 0
        t3 = 0

        for i in range(9):
            answer = row[i]
            points = point_map[i][answer]

            if answer == 0:
                t1 += points
            elif answer == 1:
                t2 += points
            elif answer == 2:
                t3 += points

        y_row = [
            (t1 / 9.0),
            (t2 / 9.0),
            (t3 / 9.0)
        ]
        y.append(y_row)

    X = np.array(X)
    y = np.array(y)

    combined = np.hstack([X, y])
    np.savetxt('my_data.csv', combined, delimiter=',', fmt='%.2f')

    print(f"Сгенерировано {len_num} строк. Данные в 'my_data.csv'")

    return X / 2.0, y


def initialize_weights(input_size, hidden_size, output_size):
    np.random.seed(42)
    W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
    W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2 / hidden_size)
    return W1, W2


def train(X_train, y_train, epochs, learning_rate, hidden_size):
    input_size = X_train.shape[1]
    output_size = y_train.shape[1]

    W1, W2 = initialize_weights(input_size, hidden_size, output_size)

    for epoch in range(epochs):
        hidden_layer_input = np.dot(X_train, W1)
        hidden_layer_output, output = forward(X_train, W1, W2)
        W1, W2 = backward(X_train, y_train, hidden_layer_input, hidden_layer_output, output, W1, W2, learning_rate)

        if epoch % 500 == 0:
            loss = np.mean((y_train - output)**2)
            print(f"Эпоха {epoch}, Ошибка: {loss:.5f}")

    return W1, W2


X_train, y_train = generate_data(4000)
X_test = np.array([
    [0, 1, 2, 2, 0, 1, 0, 2, 1],
    [1, 0, 0, 1, 0, 2, 0, 0, 1],
    [0, 0, 0, 2, 0, 2, 0, 2, 2],
    [1, 1, 0, 0, 0, 0, 0, 2, 1]
])

hidden_size = 33
epochs = 10000
learning_rate = 0.0001

W1, W2 = train(X_train, y_train, epochs, learning_rate, hidden_size)
np.save('W1.npy', W1)
np.save('W2.npy', W2)

_, y_pred = forward(X_test / 2.0, W1, W2)
print("\nPredict:")
print(y_pred*100)