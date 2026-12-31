"""智能体：D3QN（Dueling + Double DQN）与 LinUCB 基线。

cfg.dueling=True 且 cfg.double_dqn=True 即 D3QN；任一开关关闭可做 A/B 对比。
"""
import random
from collections import deque
import numpy as np

from .model import DeepDuelingMLP, MLP, DuelingMLP, make_net, load_net


class DQNAgent:
    def __init__(self, cfg, d_in: int, n_actions: int, seed: int = 0):
        self.cfg = cfg
        self.d_in = d_in
        self.n_actions = n_actions
        self.dueling = bool(getattr(cfg, "dueling", True))
        self.double = bool(getattr(cfg, "double_dqn", True))
        self.q = make_net(d_in, cfg.hidden, n_actions, dueling=self.dueling, seed=seed)
        self.target = make_net(d_in, cfg.hidden, n_actions, dueling=self.dueling, seed=seed + 1)
        self.target.copy_from(self.q)
        self.replay = deque(maxlen=cfg.replay_size)
        self.steps = 0
        self.rng = np.random.default_rng(seed + 2)
        self.replay_rng = random.Random(seed)

    # ---- 探索率 ----
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.steps / max(1, c.eps_decay))
        return c.eps_start + (c.eps_end - c.eps_start) * frac

    # ---- 选动作 ----
    def act(self, x: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.steps < self.cfg.warmup:
            return int(self.rng.integers(self.n_actions))
        if not greedy and self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        q, _ = self.q.forward(x)
        return int(np.argmax(q))

    # ---- 观测并学习 ----
    def observe(self, x, a, r, x2, done: bool):
        self.replay.append((x.astype(np.float32), int(a), float(r),
                            x2.astype(np.float32), bool(done)))
        self.steps += 1
        if len(self.replay) >= max(self.cfg.batch, self.cfg.warmup):
            self.learn()
        if self.steps % self.cfg.target_sync == 0:
            self.target.copy_from(self.q)

    def td_target(self, x2, r, done):
        """Double DQN：在线网选动作，目标网估值；关闭 double 时退回 max_a Q_target。"""
        cfg = self.cfg
        if self.double:
            q2_online, _ = self.q.forward(x2)
            a2 = np.argmax(q2_online, axis=1)
            q2_target, _ = self.target.forward(x2)
            q2_a = q2_target[np.arange(len(a2)), a2]
        else:
            q2_target, _ = self.target.forward(x2)
            q2_a = np.max(q2_target, axis=1)
        return r + cfg.gamma * q2_a * (1.0 - done)

    def learn(self, *, replacement=False):
        cfg = self.cfg
        if replacement:
            batch = self.replay_rng.choices(self.replay, k=cfg.batch)
        else:
            batch = self.replay_rng.sample(self.replay, cfg.batch)
        x = np.stack([b[0] for b in batch])
        a = np.array([b[1] for b in batch], dtype=np.int64)
        r = np.array([b[2] for b in batch], dtype=np.float32)
        x2 = np.stack([b[3] for b in batch])
        done = np.array([b[4] for b in batch], dtype=np.float32)

        y = self.td_target(x2, r, done)

        q, cache = self.q.forward(x)
        q_a = q[np.arange(len(batch)), a]
        dq = np.zeros_like(q)
        error = q_a - y
        if replacement:  # Device-style minibatches use Huber loss.
            error = np.clip(error, -1., 1.)
        dq[np.arange(len(batch)), a] = error / len(batch)
        grads = self.q.backward(cache, dq)
        self.q.adam_step(grads, lr=cfg.lr)

    # ---- 持久化 ----
    def save(self, path: str):
        self.q.save(path, cpu_levels=self.cfg.cpu_levels, gpu_levels=self.cfg.gpu_levels,
                    device_lr=self.cfg.device_lr, device_eps=self.cfg.device_eps, gamma=self.cfg.gamma)

    @staticmethod
    def load(cfg, d_in: int, n_actions: int, path: str) -> "DQNAgent":
        ag = DQNAgent(cfg, d_in, n_actions)
        ag.q = load_net(path)
        ag.target = load_net(path)
        ag.dueling = isinstance(ag.q, (DuelingMLP, DeepDuelingMLP))
        return ag


class LinUCBAgent:
    """上下文赌博机基线：每个动作一个线性模型 + UCB 探索。"""

    def __init__(self, cfg, d_in: int, n_actions: int, alpha: float = 0.5):
        self.cfg = cfg
        self.n_actions = n_actions
        self.alpha = alpha
        self.A = [np.eye(d_in) for _ in range(n_actions)]
        self.b = [np.zeros(d_in) for _ in range(n_actions)]

    def _scores(self, x):
        out = []
        for i in range(self.n_actions):
            Ainv = np.linalg.inv(self.A[i])
            theta = Ainv @ self.b[i]
            p = float(theta @ x) + self.alpha * float(np.sqrt(x @ Ainv @ x))
            out.append(p)
        return np.array(out)

    def act(self, x, greedy: bool = False) -> int:
        s = self._scores(x)
        if not greedy and np.random.random() < 0.1:
            return int(np.random.randint(self.n_actions))
        return int(np.argmax(s))

    def observe(self, x, a, r, x2, done: bool):
        self.A[a] += np.outer(x, x)
        self.b[a] += r * x
        self.steps = getattr(self, "steps", 0) + 1

    def save(self, path):
        np.savez(path, A=np.stack(self.A), b=np.stack(self.b))

    @staticmethod
    def load(cfg, d_in, n_actions, path):
        z = np.load(path)
        ag = LinUCBAgent(cfg, d_in, n_actions)
        ag.A = [z["A"][i] for i in range(n_actions)]
        ag.b = [z["b"][i] for i in range(n_actions)]
        return ag
