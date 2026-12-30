"""小型网络（numpy 手写，带 Adam 与 save/load）。

- MLP        : 经典 DQN 头，约 2.4k 参数（hidden=48）
- DuelingMLP : Dueling 双头（共享层 + V 头 + A 头），Q = V + A - mean(A)
"""
import numpy as np


class MLP:
    def __init__(self, d_in: int, hidden: int, d_out: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((d_in, hidden)) * np.sqrt(2.0 / d_in)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.W2 = (rng.standard_normal((hidden, d_out)) * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.b2 = np.zeros(d_out, dtype=np.float32)
        self.params = [self.W1, self.b1, self.W2, self.b2]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        z1 = x @ self.W1 + self.b1
        h = np.maximum(z1, 0.0)
        q = h @ self.W2 + self.b2
        cache = (x, z1, h)
        return (q[0], cache) if single else (q, cache)

    def backward(self, cache, dq: np.ndarray):
        x, z1, h = cache
        dW2 = h.T @ dq
        db2 = dq.sum(axis=0)
        dh = dq @ self.W2.T
        dz1 = dh * (z1 > 0)
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)
        return [dW1, db1, dW2, db2]

    def adam_step(self, grads, lr: float = 3e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (g * g)
            mhat = self.m[i] / (1 - beta1 ** self.t)
            vhat = self.v[i] / (1 - beta2 ** self.t)
            p -= (lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32)

    def copy_from(self, other: "MLP"):
        for p, q in zip(self.params, other.params):
            p[...] = q

    def save(self, path: str, **metadata):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, **metadata)

    @staticmethod
    def load(path: str) -> "MLP":
        z = np.load(path)
        m = MLP(z["W1"].shape[0], z["W1"].shape[1], z["W2"].shape[1])
        m.W1 = z["W1"].astype(np.float32)
        m.b1 = z["b1"].astype(np.float32)
        m.W2 = z["W2"].astype(np.float32)
        m.b2 = z["b2"].astype(np.float32)
        m.params = [m.W1, m.b1, m.W2, m.b2]
        m.m = [np.zeros_like(p) for p in m.params]
        m.v = [np.zeros_like(p) for p in m.params]
        return m


class DuelingMLP:
    """Dueling 双头网络：共享层 h=ReLU(xW1+b1)，V 头 1 维，A 头 d_out 维。

    Q(s,a) = V(s) + A(s,a) - mean_a A(s,a)
    参数顺序 [W1, b1, Wv, bv, Wa, ba]，便于逐数组导出给 C 端。
    """

    def __init__(self, d_in: int, hidden: int, d_out: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((d_in, hidden)) * np.sqrt(2.0 / d_in)).astype(np.float32)
        self.b1 = np.zeros(hidden, dtype=np.float32)
        self.Wv = (rng.standard_normal((hidden, 1)) * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.bv = np.zeros(1, dtype=np.float32)
        self.Wa = (rng.standard_normal((hidden, d_out)) * np.sqrt(2.0 / hidden)).astype(np.float32)
        self.ba = np.zeros(d_out, dtype=np.float32)
        self.params = [self.W1, self.b1, self.Wv, self.bv, self.Wa, self.ba]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        z1 = x @ self.W1 + self.b1
        h = np.maximum(z1, 0.0)
        v = h @ self.Wv + self.bv
        a = h @ self.Wa + self.ba
        q = v + a - a.mean(axis=1, keepdims=True)
        cache = (x, z1, h, v, a)
        return (q[0], cache) if single else (q, cache)

    def backward(self, cache, dq: np.ndarray):
        x, z1, h, v, a = cache
        # dQ_j/dV = 1 ; dQ_j/dA_k = delta_jk - 1/A
        dv = dq.sum(axis=1, keepdims=True)
        da = dq - dq.mean(axis=1, keepdims=True)
        dWv = h.T @ dv
        dbv = dv.sum(axis=0)
        dWa = h.T @ da
        dba = da.sum(axis=0)
        dh = dv @ self.Wv.T + da @ self.Wa.T
        dz1 = dh * (z1 > 0)
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)
        return [dW1, db1, dWv, dbv, dWa, dba]

    def adam_step(self, grads, lr: float = 3e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (g * g)
            mhat = self.m[i] / (1 - beta1 ** self.t)
            vhat = self.v[i] / (1 - beta2 ** self.t)
            p -= (lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32)

    def copy_from(self, other: "DuelingMLP"):
        for p, q in zip(self.params, other.params):
            p[...] = q

    def save(self, path: str, **metadata):
        np.savez(path, W1=self.W1, b1=self.b1, Wv=self.Wv, bv=self.bv, Wa=self.Wa, ba=self.ba,
                 **metadata)

    @staticmethod
    def load(path: str) -> "DuelingMLP":
        z = np.load(path)
        m = DuelingMLP(z["W1"].shape[0], z["W1"].shape[1], z["Wa"].shape[1])
        m.W1 = z["W1"].astype(np.float32)
        m.b1 = z["b1"].astype(np.float32)
        m.Wv = z["Wv"].astype(np.float32)
        m.bv = z["bv"].astype(np.float32)
        m.Wa = z["Wa"].astype(np.float32)
        m.ba = z["ba"].astype(np.float32)
        m.params = [m.W1, m.b1, m.Wv, m.bv, m.Wa, m.ba]
        m.m = [np.zeros_like(p) for p in m.params]
        m.v = [np.zeros_like(p) for p in m.params]
        return m


def load_net(path: str):
    """按文件里的数组键自动识别 MLP / DuelingMLP。"""
    z = np.load(path)
    if "Wa" in z.files:
        return DuelingMLP.load(path)
    return MLP.load(path)


def make_net(d_in: int, hidden: int, d_out: int, dueling: bool = True, seed: int = 0):
    if dueling:
        return DuelingMLP(d_in, hidden, d_out, seed=seed)
    return MLP(d_in, hidden, d_out, seed=seed)
