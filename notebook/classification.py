import numpy as np


def Sigmoid(z):
    return 1.0 / (1.0 + np.exp(-1.0 * z))


def Cost(p, t):
    return -1.0 * np.sum(t * np.log(p + 1e-08) + (1 - t) * np.log(1 - p + 1e-08)) / len(p)


def gradientDescent(w, X, t, epochs, learning_rate):
    costs = []
    for e in range(epochs):
        z = X @ w
        p = Sigmoid(z)
        error = p - t
        cost = Cost(p, t)
        dw = X.T @ error / len(X)
        w -= dw * learning_rate
        if e % 1000 == 0:
            costs.append((e, cost))
    return (w, costs)


def LogisticRegression(t_target, x_input, epochs, l_learning_rate):
    X = np.column_stack((np.ones(len(x_input)), x_input))
    w = np.zeros(len(X[1]))
    w, costs = gradientDescent(w, X, t_target, epochs, l_learning_rate)
    return (w, costs)
