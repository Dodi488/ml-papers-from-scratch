import numpy as np

class MLP:
    def __init__(self, W1, b1, W2, b2):
        self.W1 = W1
        self.b1 = b1
        self.W2 = W2
        self.b2 = b2
        self.x = None
        self.z1 = None
        self.a1 = None
        self.z2 = None
        self.a2 = None

    def linear(self, X, W, b):
        return X @ W + b

    def activation(self, z):
        return 1 / (1 + np.exp(-z))

    def error(self, y_pred, y_true):
        return np.mean(np.square(y_pred - y_true))

    def forward(self, x):
       self.x = x
       self.z1 = self.linear(self.x, self.W1, self.b1)
       self.a1 = self.activation(self.z1)
       self.z2 = self.linear(self.a1, self.W2, self.b2)
       self.a2 = self.activation(self.z2)

       return self.a2

    def backward(self, y_true):
        dE_dy2 = self.a2 - y_true
        dE_dx2 = 2 * (dE_dy2 * self.a2 * (1 - self.a2)) / self.a2.size
        dW2 = self.a1.T @ dE_dx2
        db2 = np.sum(dE_dx2, axis=0, keepdims=True)

        dE_dy1 = dE_dx2 @ self.W2.T
        dE_dx1 = dE_dy1 * self.a1 * (1 - self.a1)
        dW1 = self.x.T @ dE_dx1
        db1 = np.sum(dE_dx1, axis=0, keepdims=True)

        return dW1, db1, dW2, db2

    def gradient_descent(self, y_true, lr=0.1):
        dW1, db1, dW2, db2 = self.backward(y_true)
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

def grad_check(model: MLP, x: np.ndarray, y_true: np.ndarray, eps: float = 1e-6) -> bool:
    x = np.asarray(x, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)

    for name in ("W1", "b1", "W2", "b2"):
        setattr(model, name, np.asarray(getattr(model, name), dtype=np.float64))

    model.forward(x)
    dW1, db1, dW2, db2 = model.backward(y_true)

    params_and_grads = [
        ("W1", model.W1, dW1),
        ("b1", model.b1, db1),
        ("W2", model.W2, dW2),
        ("b2", model.b2, db2),
    ]

    all_passed = True

    for name, param, grad_ana in params_and_grads:
        grad_num = np.zeros_like(param, dtype=np.float64)

        for idx in np.ndindex(param.shape):
            orig = param[idx]

            param[idx] = orig + eps
            loss_plus = model.error(model.forward(x), y_true)

            param[idx] = orig - eps
            loss_minus = model.error(model.forward(x), y_true)

            param[idx] = orig
            grad_num[idx] = (loss_plus - loss_minus) / (2.0 * eps)

        diff = np.linalg.norm(grad_ana - grad_num)
        denom = max(np.linalg.norm(grad_ana), np.linalg.norm(grad_num))
        rel_error = diff / denom if denom > 0 else 0.0

        passed = rel_error < 1e-5
        all_passed = all_passed and passed
        print(f"{name}: relative error = {rel_error:.3e} ({'PASS' if passed else 'FAIL'})")

    model.forward(x)
    return all_passed

if __name__ == "__main__":
    rng = np.random.default_rng(42)

    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([[-1], [1], [1], [-1]], dtype=np.float64)

    mlp = MLP(
        W1=rng.normal(0, 0.5, size=(2, 4)),
        b1=np.zeros((1, 4), dtype=np.float64),
        W2=rng.normal(0, 0.5, size=(4, 1)),
        b2=np.zeros((1, 1), dtype=np.float64),
    )

    grad_check(mlp, X, y)
