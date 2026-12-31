"""小型网络（numpy 手写，带 Adam 与 save/load）。

- MLP        : 经典 DQN 头，约 3.1k 参数（hidden=64）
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


class DeepDuelingMLP:
    """多层 Dueling 网络。

    ``hidden_layers`` 是共享干路的每层宽度，例如
    ``(1024, 1024, 1024)``。参数顺序固定为
    ``W0, b0, W1, b1, ..., Wv, bv, Wa, ba``，这样文本和二进制导出都能
    在不依赖 Python 对象布局的情况下重建网络。保留 ``W1``/``b1`` 别名
    指向第一层，方便旧的训练和诊断代码读取输入层权重。
    """

    def __init__(self, d_in: int, hidden_layers, d_out: int, seed: int = 0):
        layers = tuple(int(v) for v in hidden_layers)
        if not layers or any(v <= 0 for v in layers):
            raise ValueError("hidden_layers 必须包含正整数")
        rng = np.random.default_rng(seed)
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.hidden_layers = layers
        dims = (self.d_in,) + layers
        self.Ws = [(rng.standard_normal((dims[i], dims[i + 1])) *
                    np.sqrt(2.0 / dims[i])).astype(np.float32)
                   for i in range(len(layers))]
        self.bs = [np.zeros(width, dtype=np.float32) for width in layers]
        last = layers[-1]
        self.Wv = (rng.standard_normal((last, 1)) * np.sqrt(2.0 / last)).astype(np.float32)
        self.bv = np.zeros(1, dtype=np.float32)
        self.Wa = (rng.standard_normal((last, self.d_out)) *
                   np.sqrt(2.0 / last)).astype(np.float32)
        self.ba = np.zeros(self.d_out, dtype=np.float32)
        self.params = []
        for w, b in zip(self.Ws, self.bs):
            self.params += [w, b]
        self.params += [self.Wv, self.bv, self.Wa, self.ba]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0
        # Compatibility aliases used by old reporting and tests.
        self.W1 = self.Ws[0]
        self.b1 = self.bs[0]

    @property
    def layer_sizes(self):
        return (self.d_in,) + self.hidden_layers

    def forward(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        hs = []
        zs = []
        h = x
        for w, b in zip(self.Ws, self.bs):
            z = h @ w + b
            zs.append(z)
            h = np.maximum(z, 0.0)
            hs.append(h)
        v = h @ self.Wv + self.bv
        a = h @ self.Wa + self.ba
        q = v + a - a.mean(axis=1, keepdims=True)
        cache = (x, zs, hs, v, a)
        return (q[0], cache) if single else (q, cache)

    def backward(self, cache, dq: np.ndarray):
        x, zs, hs, _v, _a = cache
        if dq.ndim == 1:
            dq = dq[None, :]
        batch = dq.shape[0]
        dv = dq.sum(axis=1, keepdims=True)
        da = dq - dq.mean(axis=1, keepdims=True)
        last_h = hs[-1]
        dWv = last_h.T @ dv
        dbv = dv.sum(axis=0)
        dWa = last_h.T @ da
        dba = da.sum(axis=0)
        dh = dv @ self.Wv.T + da @ self.Wa.T
        dWs = [None] * len(self.Ws)
        dbs = [None] * len(self.bs)
        for i in range(len(self.Ws) - 1, -1, -1):
            dz = dh * (zs[i] > 0)
            prev = x if i == 0 else hs[i - 1]
            dWs[i] = prev.T @ dz
            dbs[i] = dz.sum(axis=0)
            dh = dz @ self.Ws[i].T
        grads = []
        for w, b in zip(dWs, dbs):
            grads += [w / max(1, batch), b / max(1, batch)]
        grads += [dWv / max(1, batch), dbv / max(1, batch),
                  dWa / max(1, batch), dba / max(1, batch)]
        return grads

    def adam_step(self, grads, lr: float = 3e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (g * g)
            mhat = self.m[i] / (1 - beta1 ** self.t)
            vhat = self.v[i] / (1 - beta2 ** self.t)
            p -= (lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32)

    def copy_from(self, other: "DeepDuelingMLP"):
        if self.hidden_layers != other.hidden_layers:
            raise ValueError("网络结构不一致")
        for p, q in zip(self.params, other.params):
            p[...] = q

    def save(self, path: str, **metadata):
        data = {f"W{i}": w for i, w in enumerate(self.Ws)}
        data.update({f"b{i}": b for i, b in enumerate(self.bs)})
        data.update(Wv=self.Wv, bv=self.bv, Wa=self.Wa, ba=self.ba,
                    hidden_layers=np.asarray(self.hidden_layers, dtype=np.int32), **metadata)
        np.savez(path, **data)

    @staticmethod
    def load(path: str) -> "DeepDuelingMLP":
        z = np.load(path)
        if "hidden_layers" in z.files:
            layers = tuple(int(x) for x in z["hidden_layers"].tolist())
        else:
            layers = tuple(z[f"W{i}"].shape[1] for i in range(len([k for k in z.files if k.startswith("W") and k[1:].isdigit()])))
        m = DeepDuelingMLP(z["W0"].shape[0], layers, z["Wa"].shape[1])
        for i in range(len(layers)):
            m.Ws[i] = z[f"W{i}"].astype(np.float32)
            m.bs[i] = z[f"b{i}"].astype(np.float32)
        m.Wv = z["Wv"].astype(np.float32)
        m.bv = z["bv"].astype(np.float32)
        m.Wa = z["Wa"].astype(np.float32)
        m.ba = z["ba"].astype(np.float32)
        m.W1, m.b1 = m.Ws[0], m.bs[0]
        m.params = []
        for w, b in zip(m.Ws, m.bs):
            m.params += [w, b]
        m.params += [m.Wv, m.bv, m.Wa, m.ba]
        m.m = [np.zeros_like(p) for p in m.params]
        m.v = [np.zeros_like(p) for p in m.params]
        return m


def load_net(path: str):
    """按文件里的数组键自动识别 MLP / DuelingMLP。"""
    z = np.load(path)
    if "hidden_layers" in z.files or "W0" in z.files:
        return DeepDuelingMLP.load(path)
    if "Wa" in z.files:
        return DuelingMLP.load(path)
    return MLP.load(path)


def make_net(d_in: int, hidden: int, d_out: int, dueling: bool = True, seed: int = 0):
    if isinstance(hidden, (tuple, list)):
        if not dueling:
            raise ValueError("多层网络只实现 Dueling 头")
        return DeepDuelingMLP(d_in, tuple(hidden), d_out, seed=seed)
    if dueling:
        return DuelingMLP(d_in, hidden, d_out, seed=seed)
    return MLP(d_in, hidden, d_out, seed=seed)


def widen_net(net, hidden: int, seed: int = 0):
    """扩展隐藏层并保留原网络的 Q 输出。"""
    old_hidden = int(net.W1.shape[1])
    if hidden <= old_hidden:
        raise ValueError("新隐藏层必须大于旧隐藏层")
    dueling = isinstance(net, DuelingMLP)
    out = make_net(net.W1.shape[0], hidden,
                   net.Wa.shape[1] if dueling else net.W2.shape[1],
                   dueling=dueling, seed=seed)
    out.W1[:, :old_hidden] = net.W1
    out.b1[:old_hidden] = net.b1
    if dueling:
        out.Wv[:old_hidden] = net.Wv
        out.Wa[:old_hidden] = net.Wa
        out.bv[...] = net.bv
        out.ba[...] = net.ba
        out.Wv[old_hidden:] = 0.0
        out.Wa[old_hidden:] = 0.0
    else:
        out.W2[:old_hidden] = net.W2
        out.b2[...] = net.b2
        out.W2[old_hidden:] = 0.0
    out.m = [np.zeros_like(p) for p in out.params]
    out.v = [np.zeros_like(p) for p in out.params]
    out.t = getattr(net, "t", 0)
    return out


def promote_to_deep(net, hidden_layers=(1280, 1280, 1280), seed: int = 0,
                    preserve_output: bool = True):
    """把单层 Dueling 网络提升为多层网络。

    默认用恒等映射初始化新增干路，因此 ``preserve_output=True`` 时提升前后
    的 Q 值在浮点误差内一致。新增单元的输出头保持为零，后续训练可以逐步
    激活它们。设为 ``False`` 会使用完整随机初始化，适合从头训练。
    """
    if not isinstance(net, DuelingMLP):
        raise TypeError("只支持从 DuelingMLP 提升")
    layers = tuple(int(v) for v in hidden_layers)
    if len(layers) < 2 or any(v < net.W1.shape[1] for v in layers):
        raise ValueError("每个新隐藏层都必须至少容纳旧隐藏层")
    out = DeepDuelingMLP(net.W1.shape[0], layers, net.Wa.shape[1], seed=seed)
    if not preserve_output:
        return out
    old = net.W1.shape[1]
    out.Ws[0][:, :old] = net.W1
    out.bs[0][:old] = net.b1
    # 新增层复制旧激活的恒等通道，保证 ReLU 后的表示不变。
    for i in range(1, len(layers)):
        out.Ws[i].fill(0.0)
        for j in range(old):
            out.Ws[i][j, j] = 1.0
        out.bs[i].fill(0.0)
    out.Wv.fill(0.0)
    out.Wa.fill(0.0)
    out.Wv[:old] = net.Wv
    out.Wa[:old] = net.Wa
    out.bv[...] = net.bv
    out.ba[...] = net.ba
    out.params = []
    for w, b in zip(out.Ws, out.bs):
        out.params += [w, b]
    out.params += [out.Wv, out.bv, out.Wa, out.ba]
    out.m = [np.zeros_like(p) for p in out.params]
    out.v = [np.zeros_like(p) for p in out.params]
    out.t = getattr(net, "t", 0)
    return out
