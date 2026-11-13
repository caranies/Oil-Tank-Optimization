"""
train_rl.py
- SAC + PER + n-step + UTD + auto-alpha
- 每步都计算 guidance_action，但只对"实际跟随 guidance"的样本做 BC
  （guided=True），避免用启发式动作去纠正策略自主选择的动作
- ★ DAgger 式专家回放：每 N 个 episode 用 guidance 采样一条轨迹
- ★ 支持预训练 actor 加载
- ★ 支持训练时初始状态扰动
- 验证 / 早停引入 mean_progress
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
import copy
import json
import random
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
from tqdm import tqdm

from rl_env_hybrid import (
    TankerLoadingEnv,
    compute_state_dim,
    compute_action_dim,
)


def _rho_safe(first_unsafe, T):
    """The canonical rho, resolved lazily.

    `test_evaluate` imports `GaussianPolicy` from this module, so importing it at module level here
    would be a circular import. The definition lives in `test_evaluate` and remains the only copy;
    this defers the lookup to call time.
    """
    from test_evaluate import rho_from_first_unsafe as _impl
    return _impl(first_unsafe, T)


from train_surrogate import SafetyResNet

try:
    from train_surrogate import FNN
except ImportError:
    FNN = None


torch.set_float32_matmul_precision('high')
import os as _os
# Reproducibility of training, matching test_evaluate and the GA driver. Without these, cuDNN picks a
# convolution algorithm by timing and TF32 widens the arithmetic, so two runs of the same seed can
# produce different actors. See fix_search_determinism.py.
_os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except Exception:
    pass
torch.set_num_threads(1)


# ============================================================
# 策略网络
# ============================================================

class GaussianPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(GaussianPolicy, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        logits = self.mean(x)
        return logits

    def get_action(self, state, action_mask=None, deterministic=False):
        logits = self.forward(state)
        if action_mask is not None:
            mask = torch.BoolTensor(action_mask).to(logits.device)
            if mask.shape[-1] != logits.shape[-1]:
                raise ValueError(
                    f"action_mask dim {mask.shape[-1]} != logits dim {logits.shape[-1]}"
                )
            logits = logits.masked_fill(~mask, float('-inf'))

        if torch.isinf(logits).all():
            batch_size = logits.shape[0]
            dummy = torch.zeros(batch_size, dtype=torch.long, device=logits.device)
            dummy_logprob = torch.zeros(batch_size, device=logits.device)
            return dummy, dummy_logprob

        probs = F.softmax(logits, dim=-1)
        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            action = torch.multinomial(probs, 1).squeeze(1)
        log_prob = F.log_softmax(logits, dim=-1)
        return action, log_prob.gather(1, action.unsqueeze(1)).squeeze(1)


# ============================================================
# n-step + PER buffer
# ============================================================

class NStepPrioritizedBuffer:
    """n-step + PER，存储元组里增加 guidance_action 用于 behavior cloning。"""

    def __init__(self, capacity, n=3, gamma=0.99,
                 alpha=0.6, beta_start=0.4, beta_steps=50000):
        self.capacity = capacity
        self.n = int(n)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.beta_start = float(beta_start)
        self.beta_steps = int(beta_steps)
        self.beta_step = 0

        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self._window = deque(maxlen=self.n)

    def __len__(self):
        return len(self.buffer)

    def push(self, state, action, reward, next_state, done,
             guided, guidance_action):
        self._window.append(
            (state, action, reward, next_state, done, guided, guidance_action)
        )
        if done:
            self._flush()
            return
        if len(self._window) == self.n:
            self._emit_n_step()

    def _emit_n_step(self):
        R = 0.0
        for i, t in enumerate(self._window):
            R += (self.gamma ** i) * t[2]
        s0 = self._window[0][0]
        a0 = self._window[0][1]
        s_n = self._window[-1][3]
        done_n = self._window[-1][4]
        guided0 = self._window[0][5]
        guidance_action0 = self._window[0][6]
        self._store_n_step(s0, a0, R, s_n, done_n, guided0, guidance_action0)

    def _flush(self):
        while self._window:
            self._emit_n_step()
            self._window.popleft()

    def _store_n_step(self, s, a, R, s_n, done_n, guided, guidance_action):
        max_prio = self.priorities[:len(self.buffer)].max() if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append((s, a, R, s_n, done_n, guided, guidance_action))
        else:
            self.buffer[self.pos] = (s, a, R, s_n, done_n, guided, guidance_action)
        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        self.beta_step += 1
        beta = min(
            1.0,
            self.beta_start
            + (1.0 - self.beta_start) * self.beta_step / max(self.beta_steps, 1)
        )
        prios = self.priorities[:len(self.buffer)] ** self.alpha
        probs = prios / prios.sum()
        indices = np.random.choice(len(self.buffer), batch_size, p=probs, replace=False)
        samples = [self.buffer[i] for i in indices]
        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights = weights / weights.max()
        return samples, indices, weights.astype(np.float32)

    def update_priorities(self, indices, td_errors):
        for i, e in zip(indices, td_errors):
            self.priorities[i] = abs(float(e)) + 1e-6


# ============================================================
# SAC Agent
# ============================================================

class SACAgent:
    def __init__(self, state_dim, action_dim, config):
        self.config = config
        self.device = torch.device(
            "cuda"
            if config.get('rl', {}).get('use_gpu', False) and torch.cuda.is_available()
            else "cpu"
        )
        self.gamma = float(config['rl']['gamma'])
        self.tau = float(config['rl']['tau'])
        self.batch_size = int(config['rl']['batch_size'])
        self.buffer_size = int(config['rl']['buffer_size'])
        self.action_dim = action_dim
        policy_lr = float(config['rl']['policy_lr'])
        q_lr = float(config['rl']['q_lr'])

        self.n_step = int(config['rl'].get('n_step', 3))
        self.utd_ratio = int(config['rl'].get('utd_ratio', 2))
        self.per_alpha = float(config['rl'].get('per_alpha', 0.6))
        self.per_beta_start = float(config['rl'].get('per_beta_start', 0.4))
        self.per_beta_steps = int(config['rl'].get('per_beta_steps', 50000))

        # ★ 全样本 BC 系数
        self.guidance_bc_coef = float(
            config['rl'].get('guidance_bc_coef', 2.0)
        )

        # ★ 自适应 guidance 权重所需的"当前 actor logits 尺度"估计。
        # 动机：guidance 是**加在 logits 上**的（logits + w * g_norm），所以固定 w
        # 的行为强烈依赖 logits 尺度。实测：新初始化 actor 的 logits 跨度仅 0.28，
        # 而 w=50 时 guidance 项跨度 50 —— 相差 178 倍，rollout 里 actor 完全没有
        # 影响力（动作其实就是 argmax(guidance)），于是 actor 永远学不会自主决策。
        # 已训练的 actor 跨度可达 11 左右，此时同一个 w=50 又只是 4.4 倍。
        # 因此必须让 w 随尺度自适应，否则调参无法在训练过程中保持稳定。
        self.logit_std = float(config['rl'].get('logit_std_init', 1.0))
        self.logit_std_momentum = float(
            config['rl'].get('logit_std_momentum', 0.99))
        self._logit_std_update_every = int(
            config['rl'].get('logit_std_update_every', 50))
        self._logit_std_calls = 0

        # ★ 新增：guidance reward shaping（在 step 里已实现，
        #    但也可以在这里对 reward 做后处理，这里保留接口）

        self.auto_alpha = bool(config['rl'].get('auto_alpha', True))
        if self.auto_alpha:
            default_target = 0.5 * np.log(action_dim)
            self.target_entropy = float(
                config['rl'].get('target_entropy', default_target)
            )
            self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
            self.alpha_optim = optim.Adam(
                [self.log_alpha],
                lr=float(config['rl'].get('alpha_lr', 3e-4))
            )
            alpha_min = float(config['rl'].get('alpha_min', 0.01))
            alpha_max = float(config['rl'].get('alpha_max', 1.0))
            self.log_alpha_min = float(np.log(alpha_min))
            self.log_alpha_max = float(np.log(alpha_max))
            self.alpha = float(self.log_alpha.exp().item())
        else:
            self.alpha = float(config['rl']['alpha'])
            self.log_alpha = None
            self.alpha_optim = None
            self.target_entropy = None
            self.log_alpha_min = None
            self.log_alpha_max = None

        self.actor = GaussianPolicy(state_dim, action_dim).to(self.device)
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        ).to(self.device)
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        ).to(self.device)
        self.target_q1 = copy.deepcopy(self.q1).to(self.device)
        self.target_q2 = copy.deepcopy(self.q2).to(self.device)
        self.hard_update()

        self.actor_optim = optim.Adam(
            self.actor.parameters(), lr=policy_lr,
            weight_decay=float(config['rl'].get('actor_weight_decay', 1e-3)))
        self.q1_optim = optim.Adam(self.q1.parameters(), lr=q_lr)
        self.q2_optim = optim.Adam(self.q2.parameters(), lr=q_lr)

        lr_schedule_steps = int(config['rl'].get('lr_schedule_steps', 0))
        if lr_schedule_steps <= 0:
            lr_schedule_steps = int(config['rl']['max_episodes']) * 100
        max_steps = max(lr_schedule_steps, 1)
        self.actor_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.actor_optim, T_max=max_steps, eta_min=1e-6
        )
        self.q1_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.q1_optim, T_max=max_steps, eta_min=1e-6
        )
        self.q2_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.q2_optim, T_max=max_steps, eta_min=1e-6
        )

        self.buffer = NStepPrioritizedBuffer(
            capacity=self.buffer_size,
            n=self.n_step,
            gamma=self.gamma,
            alpha=self.per_alpha,
            beta_start=self.per_beta_start,
            beta_steps=self.per_beta_steps,
        )
        self.scaler = torch.cuda.amp.GradScaler() if self.device.type == 'cuda' else None
        self.train_step = 0
        print(f"使用设备: {self.device}")
        print(
            f"SAC 配置: n_step={self.n_step}, utd_ratio={self.utd_ratio}, "
            f"auto_alpha={self.auto_alpha}, buffer_size={self.buffer_size}, "
            f"guidance_bc_coef={self.guidance_bc_coef}"
        )
        if self.auto_alpha:
            print(
                f"  alpha: init={self.alpha:.4f}, "
                f"target_entropy={self.target_entropy:.4f}, "
                f"range=[{np.exp(self.log_alpha_min):.4f}, "
                f"{np.exp(self.log_alpha_max):.4f}]"
            )

    def hard_update(self):
        self.target_q1.load_state_dict(self.q1.state_dict())
        self.target_q2.load_state_dict(self.q2.state_dict())

    def soft_update(self):
        for param, target_param in zip(self.q1.parameters(), self.target_q1.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for param, target_param in zip(self.q2.parameters(), self.target_q2.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def store_transition(self, state, action, reward, next_state, done,
                         guided=False, guidance_action=-1):
        self.buffer.push(state, action, reward, next_state, done,
                         guided, guidance_action)

    def effective_guidance_weight(self, base_weight):
        """把配置里的 guidance_weight 按当前 actor 的 logits 尺度缩放。

        返回 `base_weight * logit_std`（下界用 base_weight*0.1 防止早期为 0）。
        这样 guidance 项的跨度始终约为 logits 跨度的 `base_weight` 倍，
        训练过程中 actor 变强（logits 变大）时 guidance 不会被动失效，
        也不会在早期把小 logits 完全淹没。
        """
        if base_weight <= 0:
            return 0.0
        scale = max(float(self.logit_std), 1e-3)
        return float(base_weight) * scale

    def select_action(self, state, action_mask=None, deterministic=False,
                      guidance_scores=None, force_guidance=False,
                      guidance_weight=0.0):
        if action_mask is not None and not np.any(action_mask):
            return 0

        if (force_guidance
                and guidance_scores is not None
                and np.isfinite(guidance_scores).any()):
            return int(np.nanargmax(guidance_scores))

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.actor(state_t)

            if action_mask is not None:
                mask_t = torch.BoolTensor(action_mask).to(logits.device)
                if mask_t.shape[-1] != logits.shape[-1]:
                    raise ValueError(
                        f"action_mask dim {mask_t.shape[-1]} != logits dim {logits.shape[-1]}"
                    )
                logits = logits.masked_fill(~mask_t, float('-inf'))

            # 估计 logits 尺度（EMA，按间隔采样以省开销），供自适应 guidance 权重使用。
            # 注意：logits 可能含 -inf（被掩码的动作），必须先选有限项再求 std，
            # 否则会触发 CUDA 侧断言（TensorCompare: input[0] != 0）。
            self._logit_std_calls += 1
            if self._logit_std_calls % self._logit_std_update_every == 0:
                try:
                    sel = logits[torch.isfinite(logits)]
                    if sel.numel() > 1:
                        cur = float(sel.std())
                        if np.isfinite(cur) and cur > 0.0:
                            m = self.logit_std_momentum
                            self.logit_std = m * self.logit_std + (1.0 - m) * cur
                except Exception:
                    # 尺度估计只是自适应的辅助量：任何异常都不应影响动作选择
                    pass

            if (guidance_weight > 0
                    and guidance_scores is not None
                    and np.isfinite(guidance_scores).any()):
                g = np.asarray(guidance_scores, dtype=np.float32)
                finite = np.isfinite(g)
                if finite.any():
                    g_clean = np.where(finite, g, np.nanmin(g[finite]) - 1.0)
                    g_clean = g_clean - g_clean.max()
                    denom = np.abs(g_clean).max() + 1e-6
                    g_norm = g_clean / denom
                    g_t = torch.FloatTensor(g_norm).unsqueeze(0).to(logits.device)
                    logits = logits + self.effective_guidance_weight(
                        guidance_weight) * g_t

            if torch.isinf(logits).all():
                return 0

            probs = F.softmax(logits, dim=-1)
            if deterministic:
                action = torch.argmax(probs, dim=-1)
            else:
                action = torch.multinomial(probs, 1).squeeze(1)

        return action.item()

    def train(self):
        if len(self.buffer) < self.batch_size:
            return
        for _ in range(self.utd_ratio):
            self._train_one_step()

    def _train_one_step(self):
        samples, indices, is_weights = self.buffer.sample(self.batch_size)
        (states, actions, rewards, next_states, dones,
         guided, guidance_actions) = map(np.array, zip(*samples))
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        guided = torch.BoolTensor(guided).to(self.device)
        guidance_actions = torch.LongTensor(guidance_actions).to(self.device)
        is_weights = torch.FloatTensor(is_weights).unsqueeze(1).to(self.device)

        gamma_n = self.gamma ** self.n_step

        with torch.cuda.amp.autocast(enabled=(self.scaler is not None)):
            with torch.no_grad():
                next_logits = self.actor(next_states)
                next_probs = F.softmax(next_logits, dim=-1)
                next_log_probs = F.log_softmax(next_logits, dim=-1)
                entropy = -torch.sum(next_probs * next_log_probs, dim=-1, keepdim=True)

                next_states_expanded = next_states.repeat_interleave(self.action_dim, dim=0)
                next_indices = torch.arange(self.action_dim, device=self.device).repeat(self.batch_size)
                next_one_hot = F.one_hot(next_indices, num_classes=self.action_dim).float()
                next_input = torch.cat([next_states_expanded, next_one_hot], dim=-1)
                q1_next_all = self.target_q1(next_input).view(self.batch_size, self.action_dim)
                q2_next_all = self.target_q2(next_input).view(self.batch_size, self.action_dim)
                q_next = (
                    torch.sum(next_probs * torch.min(q1_next_all, q2_next_all), dim=-1, keepdim=True)
                    + self.alpha * entropy
                )
                target_q = rewards + gamma_n * (1 - dones) * q_next

            action_one_hot = F.one_hot(actions.squeeze(1), num_classes=self.action_dim).float()
            q1 = self.q1(torch.cat([states, action_one_hot], dim=-1))
            q2 = self.q2(torch.cat([states, action_one_hot], dim=-1))

            td1 = q1 - target_q
            td2 = q2 - target_q
            q1_loss = (is_weights * td1.pow(2)).mean()
            q2_loss = (is_weights * td2.pow(2)).mean()

        self.q1_optim.zero_grad()
        self.q2_optim.zero_grad()
        if self.scaler:
            self.scaler.scale(q1_loss).backward()
            self.scaler.scale(q2_loss).backward()
            self.scaler.step(self.q1_optim)
            self.scaler.step(self.q2_optim)
        else:
            q1_loss.backward()
            q2_loss.backward()
            self.q1_optim.step()
            self.q2_optim.step()

        with torch.no_grad():
            td_errors = torch.max(td1.abs(), td2.abs()).squeeze(1).cpu().numpy()
        self.buffer.update_priorities(indices, td_errors)

        with torch.cuda.amp.autocast(enabled=(self.scaler is not None)):
            logits = self.actor(states)
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)

            states_expanded = states.repeat_interleave(self.action_dim, dim=0)
            action_indices = torch.arange(self.action_dim, device=self.device).repeat(self.batch_size)
            action_one_hot_all = F.one_hot(action_indices, num_classes=self.action_dim).float()
            q_input = torch.cat([states_expanded, action_one_hot_all], dim=-1)

            q1_all = self.q1(q_input).view(self.batch_size, self.action_dim)
            q2_all = self.q2(q_input).view(self.batch_size, self.action_dim)
            q_values = torch.min(q1_all, q2_all)

            expected_q = torch.sum(probs * q_values, dim=-1, keepdim=True)
            entropy = -torch.sum(probs * log_probs, dim=-1, keepdim=True)
            policy_loss = -torch.mean(expected_q + self.alpha * entropy)

            # BC 目标必须与"实际执行的动作"一致：只对 guided=True 的样本做 BC。
            # 若用 guidance_action >= 0 过滤，策略自主选择动作的那些状态也会被
            # 拽向启发式动作，与探索目标直接冲突。
            if self.guidance_bc_coef > 0:
                valid = guided & (guidance_actions >= 0)
                if valid.any():
                    bc_log_probs = log_probs[valid]
                    bc_targets = guidance_actions[valid]
                    bc_loss = F.nll_loss(bc_log_probs, bc_targets)
                    policy_loss = policy_loss + self.guidance_bc_coef * bc_loss

        self.actor_optim.zero_grad()
        if self.scaler:
            self.scaler.scale(policy_loss).backward()
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(),
                float(self.config['rl'].get('actor_grad_clip', 5.0)))
            self.scaler.step(self.actor_optim)
            self.scaler.update()
        else:
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(),
                float(self.config['rl'].get('actor_grad_clip', 5.0)))
            self.actor_optim.step()

        if self.auto_alpha:
            with torch.cuda.amp.autocast(enabled=(self.scaler is not None)):
                log_probs_detached = F.log_softmax(self.actor(states), dim=-1)
                probs_detached = log_probs_detached.exp()
                entropy_detached = -torch.sum(
                    probs_detached * log_probs_detached, dim=-1, keepdim=True
                )
                alpha_loss = -(
                    self.log_alpha * (entropy_detached.detach() - self.target_entropy)
                ).mean()
            self.alpha_optim.zero_grad()
            alpha_loss.backward()
            self.alpha_optim.step()
            with torch.no_grad():
                self.log_alpha.clamp_(self.log_alpha_min, self.log_alpha_max)
            self.alpha = float(self.log_alpha.exp().item())

        self.soft_update()
        self.train_step += 1
        self.actor_scheduler.step()
        self.q1_scheduler.step()
        self.q2_scheduler.step()


# ============================================================
# Surrogate 加载
# ============================================================
# 注意：这里必须与 test_evaluate.load_fnn_surrogate 使用同一套目录解析与
# 集成加载逻辑，否则 SAC 会针对一个代理训练、却在另一个代理上评估和跑 GA。
# 具体来说：models/surrogate/safety_resnet.pth（单模型）与
# models/surrogate/finetuned/safety_resnet_{0,1}.pth（微调集成）权重不同，
# 必须按 surrogate.use_finetuned 选择，并且支持多模型集成。

def _resolve_surrogate_dir(config):
    """与 test_evaluate._resolve_surrogate_dir 保持一致。"""
    base = Path(config["model_paths"]["surrogate"])
    use_ft = bool(config.get("surrogate", {}).get("use_finetuned", False))
    ft_dir = Path(config["model_paths"].get("surrogate_finetuned", base / "finetuned"))
    if use_ft and ft_dir.exists() and (ft_dir / "scaler.pkl").exists():
        return ft_dir, "finetuned"
    if (base / "scaler.pkl").exists():
        return base, "base"
    if ft_dir.exists() and (ft_dir / "scaler.pkl").exists():
        return ft_dir, "finetuned-fallback"
    raise FileNotFoundError(f"未找到 scaler.pkl：{base} 或 {ft_dir}")


def _load_fnn_ensemble(model_dir, config, device):
    """加载 SafetyResNet 集成（safety_resnet_*.pth），必要时回退到单模型/旧 FNN。"""
    input_dim = config["ship"]["n_oil"] + config["ship"]["n_ballast"]
    params = config["surrogate"].get("resnet_params", {})
    paths = sorted(model_dir.glob("safety_resnet_*.pth"))
    if not paths:
        single = model_dir / "safety_resnet.pth"
        if single.exists():
            paths = [single]
    models = []
    if paths:
        for p in paths:
            m = SafetyResNet(input_dim=input_dim,
                             width=params.get("width", 256),
                             depth=params.get("depth", 4),
                             output_dim=5, dropout_rate=0.0)
            m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
            m.eval().to(device)
            models.append(m)
        print(f"[surrogate] loaded {len(models)} FNN(s)")
        return models
    if FNN is None:
        raise FileNotFoundError(f"未找到任何 FNN 权重: {model_dir}")
    fnn_cfg = config["surrogate"].get("fnn_params", {})
    m = FNN(input_dim=input_dim, hidden_sizes=fnn_cfg["hidden_sizes"],
            output_dim=5, dropout_rate=0.0)
    m.load_state_dict(torch.load(model_dir / "fnn_model.pth",
                                 map_location="cpu", weights_only=True))
    m.eval().to(device)
    return [m]


class FastFNNSurrogate:
    """与 test_evaluate.FastFNNSurrogate 同构：输入 [oil; ballast]，输出 5 维安全量。"""

    def __init__(self, fnn_models, scaler, y_scaler, device):
        self.fnn_models = list(fnn_models)
        self.scaler = scaler
        self.y_scaler = y_scaler
        self.device = device
        self._n_models = len(self.fnn_models)
        for m in self.fnn_models:
            m.eval()
            m.to(device)
        self.x_mean = torch.as_tensor(scaler.mean_, dtype=torch.float32, device=device)
        self.x_scale = torch.as_tensor(scaler.scale_, dtype=torch.float32, device=device)
        self.y_mean = torch.as_tensor(y_scaler.mean_, dtype=torch.float32, device=device)
        self.y_scale = torch.as_tensor(y_scaler.scale_, dtype=torch.float32, device=device)

    def predict_tensor(self, X):
        if not torch.is_tensor(X):
            X_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        else:
            X_t = X
        if X_t.device != self.device:
            X_t = X_t.to(self.device, non_blocking=True)
        with torch.inference_mode():
            X_scaled = (X_t - self.x_mean) / self.x_scale
            if self._n_models == 1:
                pred_scaled = self.fnn_models[0](X_scaled)
            else:
                pred_scaled = torch.stack(
                    [m(X_scaled) for m in self.fnn_models], dim=0).mean(dim=0)
            return pred_scaled * self.y_scale + self.y_mean

    def predict(self, X):
        return self.predict_tensor(X).cpu().numpy()


def load_fnn_surrogate(config):
    model_dir, source = _resolve_surrogate_dir(config)
    print(f"[surrogate] using dir: {model_dir} ({source})")
    scaler = joblib.load(model_dir / "scaler.pkl")
    y_scaler = joblib.load(model_dir / "y_scaler.pkl")
    use_gpu = config.get('rl', {}).get('use_gpu', False) and torch.cuda.is_available()
    device = torch.device("cuda" if use_gpu else "cpu")
    fnn_models = _load_fnn_ensemble(model_dir, config, device)
    surrogate = FastFNNSurrogate(fnn_models=fnn_models, scaler=scaler,
                                 y_scaler=y_scaler, device=device)
    # 与 test_evaluate.load_fnn_surrogate 保持一致：固定批量，保证预测不随
    # "调用如何分组"变化（否则训练与 GA 评估会用到不同的物理响应）。
    fs = config.get("surrogate", {}).get("fixed_batch_size", 256)
    if fs:
        from test_evaluate import FixedBatchSurrogate
        surrogate = FixedBatchSurrogate(surrogate, batch_size=fs)
        print(f"[surrogate] fixed batch padding -> {surrogate.batch_size}")
    print(f"Surrogate device: {device}")
    return surrogate, y_scaler


def load_config(config_path="config_ver1.yaml"):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ============================================================
# 工具函数
# ============================================================

def _make_validation_orders(n_oil, n_stages, count, seed=20260915):
    rng = np.random.RandomState(seed)
    orders = []
    for _ in range(count):
        tanks = np.repeat(np.arange(n_oil), n_stages)
        rng.shuffle(tanks)
        seen = np.zeros(n_oil, dtype=np.int32)
        order = []
        for tank in tanks:
            order.append((int(tank), int(seen[tank])))
            seen[tank] += 1
        orders.append(order)
    return orders


# ---------------------------------------------------------------------------
# 跨轮可比性：锚定序列集与筛选分数
# ---------------------------------------------------------------------------
# 问题：rho_safe 强依赖加载顺序（同一策略在 GA 序列上 0.677、在随机序列上
# 0.354），而每个迭代轮都会重写 best_sequences_topk.json。于是"续跑基线"实际
# 是把**上一轮的模型**放到**本轮的 GA 序列**上评估——序列集换了，rho_safe 的
# 变化既可能来自模型变好，也可能只来自本轮序列恰好更容易。跨轮比较因此不成立。
#
# 修法：另设一组**固定**锚定序列（由固定种子生成，每轮相同），把模型在这组
# 序列上的筛选分数持久化到磁盘。续跑时读出上一轮的记录并打印，于是
# "本轮模型 vs 上轮模型"的差值就只反映模型本身的变化。
_ANCHOR_SEED = 20260101


def _anchor_orders(n_oil, n_stages, count):
    return _make_validation_orders(n_oil, n_stages, count, seed=_ANCHOR_SEED)


def _anchor_path(config, save_dir):
    p = config['rl'].get('anchor_score_file')
    return Path(p) if p else (Path(save_dir) / 'anchor_score.json')


def _anchor_score(config, surrogate, agent, orders, force_guidance,
                  primary_hard, primary_rho):
    """与筛选键同口径的锚定分数，用于跨轮比较。"""
    val = evaluate_policy(config, surrogate, agent, orders,
                          force_guidance=force_guidance)
    hard = int(val['total_hard_failures'])
    rho = float(val['mean_rho_safe'])
    return {
        'rho_safe': rho,
        'hard_failures': hard,
        'final_violation': float(val['mean_final_violation']),
        'accumulated_violation': float(val['mean_accumulated_violation']),
        'max_violation': float(val['mean_max_violation']),
        'moved': float(val['mean_moved']),
        'reward': float(val['mean_reward']),
        'feasible_rate': float(val['feasible_rate']),
        'n_anchors': int(len(orders)),
    }


def _load_anchor_score(path):
    try:
        if Path(path).exists():
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
    except Exception:
        pass
    return None


def _save_anchor_score(path, rec):
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(rec, f, indent=2)
    except Exception as e:
        print(f"[anchor] [warn] 锚定分数写入失败: {e}")


def _get_guidance_probability(ep, config):
    rl = config['rl']
    start = float(
        rl.get('guidance_probability_start',
               rl.get('guidance_probability', 0.95))
    )
    end = float(rl.get('guidance_probability_end', 0.5))
    max_ep = int(rl['max_episodes'])
    decay_episodes = int(rl.get('guidance_decay_episodes', 0))
    if decay_episodes <= 0:
        decay_episodes = max(1, int(max_ep * 0.6))
    if ep >= decay_episodes:
        return end
    progress = ep / decay_episodes
    return start + (end - start) * progress


def _load_ga_sequences(config):
    path = Path(config['rl'].get('ga_sequence_file', 'best_sequences_topk.json'))
    if not path.exists():
        return []

    n_oil = int(config['ship']['n_oil'])
    n_stages = len(config['stages'])
    expected_len = n_oil * n_stages

    with open(path, 'r', encoding='utf-8') as f:
        raw = json.load(f)

    sequences = []
    skipped = 0
    for seq in raw:
        try:
            pairs = [(int(t), int(s)) for t, s in seq]
        except (TypeError, ValueError):
            skipped += 1
            continue

        if len(pairs) != expected_len:
            skipped += 1
            continue

        counts = {}
        valid = True
        for tank, stage in pairs:
            if not (0 <= tank < n_oil and 0 <= stage < n_stages):
                valid = False
                break
            expected = counts.get(tank, 0)
            if stage != expected:
                valid = False
                break
            counts[tank] = expected + 1
        if not valid:
            skipped += 1
            continue

        if len(counts) != n_oil:
            skipped += 1
            continue

        sequences.append(pairs)

    if skipped > 0:
        print(f"_load_ga_sequences: skipped {skipped} invalid sequences "
              f"(out of {len(raw)})")
    return sequences


def _rse_span_set(bounds):
    import real_sim_eval as _R
    return _R.spans_from_bounds(bounds)


def _rse_violation_of(metrics, bounds, spans):
    import real_sim_eval as _R
    return _R._violations(metrics, bounds, spans)


def _state_violation(env):
    total = 0.0
    worst = 0.0
    for name in env.metric_order:
        v = env._metric_violation(name)
        total += v
        if v > worst:
            worst = v
    return total, worst


# ============================================================
# 评估（验证集）
# ============================================================

def evaluate_policy(config, surrogate, agent, orders, force_guidance=False,
                    guidance_weight=None):
    # ★ 必须显式传 future_horizon，否则会落在 TankerLoadingEnv 的默认值（3）。
    # 对 "w/o Future-Task" 消融（future_horizon=0），actor 是按 52 维状态构建的，
    # 而验证用的 env 若用默认 fh=3 就会给出 58 维状态，直接报
    #   mat1 and mat2 shapes cannot be multiplied (1x58 and 52x256)
    # 从而在第一次验证时崩溃（实测 train_ablation_actors 的第二个 actor）。
    _fh = int(config.get('rl', {}).get('future_horizon', 3))
    env = TankerLoadingEnv(config, surrogate, future_horizon=_fh)
    env.violation_ema = {name: 0.0 for name in env.metric_order}
    env.sensitivity_ema = {name: 1.0 for name in env.metric_order}
    env.episode_violations = []

    rewards, moved = [], []
    feasible = 0
    accumulated_violations = []
    max_violations = []
    final_violations = []
    mean_violations = []
    hard_failures = []
    rho_list = []

    if len(orders) == 0:
        return {
            'feasible_rate': 0.0,
            'mean_moved': 0.0,
            'mean_reward': 0.0,
            'mean_accumulated_violation': 0.0,
            'mean_max_violation': 0.0,
            'mean_final_violation': 0.0,
            'mean_mean_violation': 0.0,
            'total_hard_failures': 0,
            'mean_rho_safe': 0.0,
        }

    max_steps = (
        int(config['rl'].get('max_ballast_steps_per_oil', 100)) * len(orders[0])
        + len(orders[0]) + 2
    )

    validation_guidance_weight = (
        float(config['rl'].get('validation_guidance_weight', 0.3))
        if guidance_weight is None else float(guidance_weight))
    _unused_validation_guidance_weight = float(
        config['rl'].get('validation_guidance_weight', 0.3)
    )

    for order in orders:
        state = env.reset(order)
        done = False
        total_reward = 0.0
        total_moved = 0.0
        failure = None
        acc_viol = 0.0
        max_viol = 0.0
        step_count = 0
        # rho_safe 的分子：本 order 内"安全到达"的最远油阶段。
        # 改为显式记录每一个油阶段结束时 (current_step, is_safe)，循环结束后
        # 再统一取最大值——不再依赖"事后对 env 状态套谓词"的写法。
        # 该写法可逐项打印核对，便于定位口径问题。
        oil_checkpoints = []
        prev_op = env.current_step

        v_total, v_worst = _state_violation(env)
        acc_viol += v_total
        max_viol = max(max_viol, v_worst)
        step_count += 1

        for _ in range(max_steps):
            mask = env.get_action_mask()
            if not np.any(mask):
                # Close this stage and carry on, exactly as the genetic search does in
                # test_evaluate._rollout_sequence. Breaking here charged the rollout only for the stages it
                # reached, so a policy that deadlocked at stage ten accumulated a smaller V_acc than one that
                # survived to stage twenty-five - and since models are selected by V_acc, the bias rewarded
                # dying early. That is the opposite of what the metric is for, and it made the selection key
                # and the acceptance criterion disagree about what a good plan is.
                failure = failure or 'no_feasible_ballast_action'
                if env.current_step > prev_op:
                    _vt, _vw = _state_violation(env)
                    # the stage's own end is charged once, here, not again by the loop's checkpoint block
                    if not any(int(c[0]) >= int(env.current_step) for c in oil_checkpoints):
                        oil_checkpoints.append((int(env.current_step), bool(env.is_safe())))
                        acc_viol += _vt
                        max_viol = max(max_viol, _vw)
                        prev_op = int(env.current_step)
                if int(env.current_step) >= int(env.T):
                    break
                try:
                    env.phase = 1
                    env.step(0)
                except Exception:
                    break
                continue

            guidance = env.get_first_tank_guidance(mask)
            has_guidance = np.isfinite(guidance).any()
            if not has_guidance:
                guidance = env._fallback_guidance(mask)
                has_guidance = np.isfinite(guidance).any()

            action = agent.select_action(
                state,
                action_mask=mask,
                deterministic=True,
                guidance_scores=guidance,
                guidance_weight=(
                    validation_guidance_weight if has_guidance else 0.0
                ),
                force_guidance=(
                    force_guidance and has_guidance
                ),
            )
            state, reward, done, info = env.step(action)
            total_reward += reward
            total_moved += float(info.get('ballast_moved', 0.0))

            if info.get('failure_reason'):
                failure = info.get('failure_reason')

            v_total, v_worst = _state_violation(env)
            acc_viol += v_total
            max_viol = max(max_viol, v_worst)
            step_count += 1

            # 每个油阶段结束时记录一次检查点（加完油之后的状态）
            if env.current_step > prev_op:
                oil_checkpoints.append((int(env.current_step), bool(env.is_safe())))
                prev_op = env.current_step

            if done:
                break

        final_v_total, final_v_worst = _state_violation(env)

        # Judge the stage ends, not the moment the oil went aboard.
        #
        # A checkpoint taken when `current_step` increments is the post-load transient: the load is what pushes the
        # attitude out, and the adjustment that follows is what brings it back. Sampling there made `rho_safe` zero for
        # every episode of every run, including controllers that score 0.77-0.97 when judged on stage ends, and it made
        # V_acc count transients at every step. `env._stage_ends` holds the states where a stage actually ended, so the
        # number reported here is the one the search optimises and the one the plant is asked about.
        bounds = config.get("eval_bounds") or config.get("safety") or {}
        spans = _rse_span_set(bounds)
        ends = list(getattr(env, "_stage_ends", []) or [])
        acc_viol = 0.0
        max_viol = 0.0
        first_bad = None
        for _c in ends:
            _t, _w = _rse_violation_of(_c["metrics"], bounds, spans)
            acc_viol += float(_t)
            if float(_w) > max_viol:
                max_viol = float(_w)
            if first_bad is None and float(_w) > 1e-12:
                first_bad = int(_c["step"])
        if first_bad is None and env.current_step < env.T:
            # the stage it died in is the first one it lost
            first_bad = int(env.current_step) + 1
            acc_viol += float(final_v_total)
            max_viol = max(max_viol, final_v_worst)

        rho_safe = _rho_safe(first_bad, env.T)
        last_safe_step = int(rho_safe * env.T)
        reached_end = env.current_step >= env.T

        # 成功与否以"是否跑完全部油阶段"判定，而不是以 done 判定：
        # max_steps 用尽退出循环时 done 仍为 False。
        is_feasible = bool(
            reached_end and failure is None and max_viol <= 1e-12
        )
        feasible += int(is_feasible)

        accumulated_violations.append(acc_viol)
        max_violations.append(max_viol)
        final_violations.append(final_v_total)
        mean_violations.append(acc_viol / max(step_count, 1))
        hard_failures.append(1 if failure else 0)
        rewards.append(total_reward)
        moved.append(total_moved)
        rho_list.append(rho_safe)

    return {
        'feasible_rate': feasible / len(orders),
        'mean_moved': float(np.mean(moved)),
        'mean_reward': float(np.mean(rewards)),
        'mean_accumulated_violation': float(np.mean(accumulated_violations)),
        'mean_max_violation': float(np.mean(max_violations)),
        'mean_final_violation': float(np.mean(final_violations)),
        'mean_mean_violation': float(np.mean(mean_violations)),
        'total_hard_failures': int(np.sum(hard_failures)),
        'mean_rho_safe': float(np.mean(rho_list)),
    }


# ============================================================
# ★ DAgger 式专家回放
# ============================================================

def collect_expert_episode(env, agent, max_steps=500):
    """用 guidance 采样一条专家轨迹，存入 buffer。

    这条轨迹的每一步都标记 guided=True，guidance_action=action。
    目的是给 SAC 提供大量高质量样本，加速 Q 函数学习。

    注意：reset() 会在初始状态已经安全时把 phase 置为 1（直接进入装油阶段）。
    而 get_first_tank_guidance 只在 phase==0 时返回有限分数，所以那种情况下本
    函数**每一步都取不到 guidance、循环第一步就 break、返回 0 步**——DAgger 因此
    一直静默地存 0 步（日志里的 "expert replay 0 steps stored"）。这里改成：
    phase!=0 时不中断，而是直接 step(0) 让环境推进油阶段（环境在 phase 1 会忽略
    传入的动作），这样专家轨迹才能真正被采集。
    """
    state = env.reset()
    done = False
    steps = 0
    total_reward = 0.0

    while not done and steps < max_steps:
        if env.current_step >= env.T:
            break

        if env.phase == 0:
            mask = env.get_action_mask()
            if not np.any(mask):
                break
            guidance = env.get_first_tank_guidance(mask)
            if not np.isfinite(guidance).any():
                guidance = env._fallback_guidance(mask)
            if not np.isfinite(guidance).any():
                # 没有任何可用 guidance：交给环境推进（下面 step(0)）
                action = 0
            else:
                action = int(np.argmax(guidance))
        else:
            # phase 1：环境忽略动作、直接装油；用 0 表示"无压载动作"
            action = 0

        was_ballast_phase = (env.phase == 0)
        next_state, reward, done, _info = env.step(action)

        # 只把"有专家含义"的压载步写进 buffer，避免把 phase 1 的无动作步
        # 也标成 guided=True 污染行为克隆目标。
        if was_ballast_phase:
            agent.store_transition(state, action, reward, next_state, done,
                                   guided=True, guidance_action=action)

        state = next_state
        steps += 1
        total_reward += reward

    return total_reward, steps


# ============================================================
# 主训练函数
# ============================================================

def train_rl(config, resume_path=None, round_idx=0):
    surrogate, _ = load_fnn_surrogate(config)
    fh = int(config.get('rl', {}).get('future_horizon', 3))
    env = TankerLoadingEnv(config, surrogate, future_horizon=fh)
    agent = SACAgent(env.state_dim, env.action_size, config)

    env_fail_penalty = float(
        config['reward'].get('infeasible_penalty',
                             config['safety'].get('hard_penalty', 20.0))
    )

    # ★ 预训练 actor 加载（如果配置了）
    pretrained = config['rl'].get('pretrained_actor')
    if resume_path is None and pretrained and Path(pretrained).exists():
        try:
            state = torch.load(pretrained, map_location="cpu", weights_only=True)
            actor_sd = agent.actor.state_dict()
            compatible = True
            for k, v in state.items():
                if k in actor_sd and actor_sd[k].shape != v.shape:
                    compatible = False
                    break
            if compatible:
                agent.actor.load_state_dict(state)
                print(f"[Round {round_idx}] Loaded pretrained actor from {pretrained}")
            else:
                print(f"[Round {round_idx}] Skip pretrained: shape mismatch")
        except Exception as e:
            print(f"[Round {round_idx}] Failed to load pretrained: {e}")

    if resume_path is not None and Path(resume_path).exists():
        try:
            state = torch.load(resume_path, map_location="cpu", weights_only=True)
            actor_sd = agent.actor.state_dict()
            compatible = True
            for k, v in state.items():
                if k in actor_sd and actor_sd[k].shape != v.shape:
                    compatible = False
                    break
            if compatible:
                agent.actor.load_state_dict(state)
                print(f"[Round {round_idx}] Resumed actor from {resume_path}")
            else:
                print(f"[Round {round_idx}] Skip resume: shape mismatch at {resume_path}")
        except Exception as e:
            print(f"[Round {round_idx}] Failed to resume from {resume_path}: {e}")
    else:
        print(f"[Round {round_idx}] Training SAC from scratch")

    max_episodes = int(config['rl']['max_episodes'])
    update_interval = int(config['rl'].get('update_interval', 4))
    log_episode_detail = config['rl'].get('log_episode_detail', False)

    guidance_start = float(
        config['rl'].get('guidance_probability_start',
                         config['rl'].get('guidance_probability', 0.95))
    )
    guidance_end = float(config['rl'].get('guidance_probability_end', 0.5))

    validation_force_guidance = bool(
        config['rl'].get('validation_force_guidance', False)
    )

    # 训练 rollout 的 guidance 混合权重（与验证/eval 的一致）
    blend_w = float(config['rl'].get('train_guidance_weight', 0.3))

    # BC 系数退火：早期强模仿 guidance 做冷启动，后期交给 RL
    bc_start = float(config['rl'].get('guidance_bc_coef',
                                      agent.guidance_bc_coef))
    bc_end = float(config['rl'].get('guidance_bc_coef_end', 0.2))
    bc_decay_ep = int(config['rl'].get('guidance_bc_decay_episodes', 0) or
                      max(1, int(0.2 * max_episodes)))

    # ★ 断点续跑时的课程时钟说明（重要）
    # 课程调度统一用**本轮 ep**（每轮从 1 开始），因此"本轮第 1 个 episode"
    # 天然就对应课程序号 1 —— 续跑时退火本来就会从头走一遍，不需要额外偏移。
    # 这里保留 _curriculum_offset 仅用于显式关闭（=1 时退化为"续跑即用末端值"
    # 的旧行为，供对照实验用）。
    #
    # 真正需要处理的是**退火长度**：若本轮预算（max_episodes）短于 bc_decay，
    # 退火走不完就被早停打断，策略始终停在"高 BC 压制"状态。续跑时若配置了
    # resume_bc_decay_episodes，就用它作为本轮的退火长度，保证能退到底。
    _curriculum_offset = 0
    if resume_path is not None and not bool(
            config['rl'].get('curriculum_warmup_on_resume', True)):
        _curriculum_offset = 1  # 关闭：续跑直接从课程末端开始（旧行为）
        print(f"[Round {round_idx}] curriculum_warmup_on_resume=false，"
              f"课程时钟不复位（旧行为）")
    _resume_decay = config['rl'].get('resume_bc_decay_episodes')
    if resume_path is not None and _resume_decay:
        bc_decay_ep = max(1, int(_resume_decay))
        print(f"[Round {round_idx}] 续跑退火长度设为 {bc_decay_ep} "
              f"（确保本轮预算内能退火到底）")

    def _bc_coef(ep):
        cep = max(1, ep - _curriculum_offset)
        if cep >= bc_decay_ep:
            return bc_end
        # 用 (cep-1)/(decay-1) 归一化，使课程序号 1 恰好等于 bc_start（精确端点）
        frac = (cep - 1) / max(1, bc_decay_ep - 1)
        return bc_start + (bc_end - bc_start) * frac

    ga_seq_ratio = float(config['rl'].get('ga_seq_ratio', 0.30))
    ga_sequences = _load_ga_sequences(config)
    if ga_sequences:
        print(f"Loaded {len(ga_sequences)} GA sequences for mixed training, "
              f"ratio={ga_seq_ratio:.3f}")
    else:
        print("No GA sequences found; training with random orders only.")

    # ★ 新增：DAgger 专家回放配置
    expert_replay_interval = int(config['rl'].get('expert_replay_interval', 10))
    expert_replay_episodes = int(config['rl'].get('expert_replay_episodes', 1))

    # ★ 新增：训练时初始状态扰动
    train_noise = float(config['rl'].get('train_instance_noise', 0.0))

    all_rewards = []
    all_ep_components = []
    comp_keys = ['time_penalty', 'move_penalty', 'change_reward',
                 'safe_transition', 'final_reward', 'switch_penalty',
                 'precision_bonus', 'tank_limit_penalty', 'fill_penalty',
                 'direction_switch_penalty', 'repeat_action_penalty',
                 'moment_oscillation_penalty', 'oil_step_bonus']

    save_dir = Path(config['model_paths']['rl_actor']).parent
    save_dir.mkdir(parents=True, exist_ok=True)

    validation_interval = int(config['rl'].get('validation_interval', 25))
    validation_episodes = int(config['rl'].get('validation_episodes', 16))
    early_stop_threshold = int(config['rl'].get('early_stop_threshold', 500))
    # ★ 不要在这里硬覆盖配置值。
    # 原来写着 if early_stop_threshold < 200: =500  和  if patience < 10: =15，
    # 于是配置里写 patience=8 会被**静默改回 15**（旧注释还留着"至少 10"，但
    # 配置默认是 15，两者对不上）。这正是"patience=8 却看到 no_improve>10"的原因：
    # 生效值一直是 15。
    # 现在只做"防止非法值"的最小保护（<=0 视为未设置），其余一律以配置为准。
    if early_stop_threshold <= 0:
        early_stop_threshold = 500
    patience = int(config['rl'].get('early_stop_patience', 15))
    if patience <= 0:
        patience = 15
    print(f"[early-stop] threshold={early_stop_threshold} episodes, "
          f"patience={patience} validations, interval={validation_interval} "
          f"-> earliest stop = {early_stop_threshold + patience * validation_interval} "
          f"episodes")
    validation_orders = _make_validation_orders(env.n_o, len(env.stages), validation_episodes)
    # 第二组验证序列：GA 进化序列（若可用）。rho_safe 强依赖加载顺序，实测同一
    # 策略在 GA 序列上 0.677、在随机序列上 0.354，因此必须分开评估。
    validation_ga_orders = list(ga_sequences) if ga_sequences else []
    # 第三组：固定锚定序列，用于**跨轮可比**的模型比较（见 _anchor_orders 说明）
    anchor_orders = _anchor_orders(env.n_o, len(env.stages), validation_episodes)
    _a_path = _anchor_path(config, save_dir)
    prev_anchor = _load_anchor_score(_a_path)
    best_validation = None
    best_actor_state = None
    best_critic_state = None
    no_improve_count = 0

    # ★ 续跑时的"best 覆盖"保护。
    # 问题：best_validation 每轮都重置为 None，于是续跑那轮的**第一次**验证
    # 必定判为"新最优"，把上一轮更好的 sac_actor_best.pth 直接覆盖掉。
    # 实测就是如此：19:10 的第 1 轮最优模型，在 20:45 被第 2 轮早期（更差）的
    # 模型覆盖，最终部署的是更差的那一个。
    # 修法：续跑时先评估**当前（=上一轮最优）**模型，用它作为本轮的初始最优；
    # 只有当本轮真的更好时才会覆盖，否则旧的最优模型原样保留。
    if resume_path is not None and bool(
            config['rl'].get('keep_prev_best_on_resume', True)):
        try:
            _seed_val = evaluate_policy(
                config, surrogate, agent, validation_orders,
                force_guidance=validation_force_guidance,
            )
            if validation_ga_orders:
                _seed_ga = evaluate_policy(
                    config, surrogate, agent, validation_ga_orders,
                    force_guidance=validation_force_guidance,
                )
                _seed_val['mean_rho_safe_ga'] = _seed_ga['mean_rho_safe']
                _seed_val['hard_failures_ga'] = _seed_ga['total_hard_failures']
            best_validation = _seed_val
            best_actor_state = {
                k: v.detach().cpu().clone()
                for k, v in agent.actor.state_dict().items()
            }
            best_critic_state = {
                k: v.detach().cpu().clone()
                for k, v in agent.q1.state_dict().items()
            }
            _s_rho = _seed_val.get('mean_rho_safe_ga', _seed_val['mean_rho_safe'])
            _s_hard = _seed_val.get('hard_failures_ga',
                                    _seed_val['total_hard_failures'])
            print(f"[Round {round_idx}] 续跑基线（当前模型）："
                  f"rho_safe_ga={_s_rho:.3f} hard={_s_hard} "
                  f"rho_safe_random={_seed_val['mean_rho_safe']:.3f}")
            # ★ 锚定比较：rho_safe_ga 用的是**本轮**的 GA 序列，序列集每轮都会
            # 被重写，因此它**不能**跨轮比较。下面这组数用固定锚定序列，与前几轮
            # 完全同序，才能回答"模型是否真的变好了"。
            try:
                _cur_anchor = _anchor_score(
                    config, surrogate, agent, anchor_orders,
                    validation_force_guidance, _s_hard, _s_rho)
                _cur_anchor['round'] = int(round_idx)
                if prev_anchor:
                    print(f"[Round {round_idx}] ★ 锚定比较（固定序列，跨轮可比）: "
                          f"本模型 rho={_cur_anchor['rho_safe']:.3f} "
                          f"hard={_cur_anchor['hard_failures']}  |  "
                          f"上一轮记录(round {prev_anchor.get('round', '?')}) "
                          f"rho={float(prev_anchor.get('rho_safe', float('nan'))):.3f} "
                          f"hard={prev_anchor.get('hard_failures')}  |  "
                          f"Δrho={_cur_anchor['rho_safe'] - float(prev_anchor.get('rho_safe', _cur_anchor['rho_safe'])):+.3f}")
                else:
                    print(f"[Round {round_idx}] ★ 锚定分数（固定序列，无历史可比）: "
                          f"rho={_cur_anchor['rho_safe']:.3f} "
                          f"hard={_cur_anchor['hard_failures']}")
                _save_anchor_score(_a_path, _cur_anchor)
            except Exception as _ae:
                print(f"[Round {round_idx}] [warn] 锚定评估失败: {_ae}")
            print(f"[Round {round_idx}] 本轮只有在优于该基线时才会覆盖 "
                  f"sac_actor_best.pth")
        except Exception as e:
            print(f"[Round {round_idx}] [warn] 续跑基线评估失败，"
                  f"退回原行为（首轮验证即视为最优）: {e}")
            best_validation = None
            best_actor_state = None
            best_critic_state = None

    print("开始训练 SAC ...")
    print(
        f"guidance 退火：start={guidance_start:.3f}, end={guidance_end:.3f}, "
        f"decay_episodes={config['rl'].get('guidance_decay_episodes', 'auto')}, "
        f"validation_force_guidance={validation_force_guidance}, "
        f"ga_seq_ratio={ga_seq_ratio:.3f}, "
        f"early_stop_threshold={early_stop_threshold}, patience={patience}"
    )
    print(
        f"★ 新增: guidance_bc_coef={agent.guidance_bc_coef}, "
        f"expert_replay_interval={expert_replay_interval}, "
        f"train_instance_noise={train_noise}"
    )

    pbar = tqdm(total=max_episodes, desc="Training Episodes")
    for ep in range(1, max_episodes + 1):
        # 课程时钟：本轮 ep 即课程序号（每轮从 1 开始，续跑时退火自然重放一遍）
        _cep = max(1, ep - _curriculum_offset)
        guidance_prob = _get_guidance_probability(_cep, config)
        # BC 系数退火（早期强模仿 guidance，后期交给 RL）
        agent.guidance_bc_coef = _bc_coef(ep)

        # ---------- 采样初始序列 ----------
        if ga_sequences and random.random() < ga_seq_ratio:
            order = random.choice(ga_sequences)
            state = env.reset(order, init_noise=train_noise, noise_seed=ep)
            is_ga_episode = True
        else:
            state = env.reset(init_noise=train_noise, noise_seed=ep)
            is_ga_episode = False

        done = False
        total_reward = 0
        step = 0
        ep_components = {k: 0.0 for k in comp_keys}
        step_history = [] if log_episode_detail else None

        while not done:
            mask = env.get_action_mask()
            if not np.any(mask):
                done = True
                info = {'failure_reason': 'no_feasible_action',
                        'ballast_moved': 0.0}
                agent.store_transition(state, 0, -env_fail_penalty,
                                       state, True, guided=False,
                                       guidance_action=-1)
                break

            # ★ 关键改动：每步都计算 guidance_action（无条件）
            guidance = env.get_first_tank_guidance(mask)
            has_guidance = np.isfinite(guidance).any()
            if not has_guidance:
                guidance = env._fallback_guidance(mask)
                has_guidance = np.isfinite(guidance).any()

            if has_guidance:
                # 与执行侧保持一致：用 nanargmax 而非 argmax，
                # 否则 guidance 含 NaN 时 BC 目标可能指向另一个（不可行的）动作
                guidance_action = int(np.nanargmax(guidance))
            else:
                guidance_action = -1

            # 是否强制用 guidance 执行（探索策略）
            guided = has_guidance and random.random() < guidance_prob
            # 非强制时按与验证/eval 相同的混合权重执行，避免
            # "训练从未产生过验证所执行的策略"这一分布不一致
            action = agent.select_action(
                state, action_mask=mask,
                guidance_scores=guidance if has_guidance else None,
                force_guidance=guided,
                guidance_weight=(
                    0.0 if guided else
                    (blend_w if has_guidance else 0.0)))

            next_state, reward, done, info = env.step(action)
            for key in comp_keys:
                ep_components[key] += info.get(key, 0.0)
            total_reward += reward

            # ★ 存储时 guidance_action 总是有效（>= 0）
            agent.store_transition(state, action, reward, next_state, done,
                                   guided=guided,
                                   guidance_action=guidance_action)

            if log_episode_detail:
                step_history.append({
                    'step': step,
                    'action': info.get('action_desc', ''),
                    'oil': info.get('oil_desc', ''),
                    'trim': info.get('trim', 0.0),
                    'heel': info.get('heel', 0.0),
                    'gm': info.get('gm', 0.0),
                    'maxsfp': info.get('maxsfp', 0.0),
                    'maxbmp': info.get('maxbmp', 0.0),
                    'ballast_moved': info.get('ballast_moved', 0.0),
                    'reward_step': reward,
                })

            if step % update_interval == 0:
                agent.train()

            state = next_state
            step += 1
            if step > 500:
                break

        all_rewards.append(total_reward)
        all_ep_components.append({
            'components': ep_components,
            'steps': step,
            'is_ga_episode': is_ga_episode,
        })
        pbar.update(1)

        env.update_penalty_coeffs()

        # ★ 新增：DAgger 式专家回放
        if expert_replay_interval > 0 and ep % expert_replay_interval == 0:
            expert_steps_total = 0
            for _ in range(expert_replay_episodes):
                try:
                    _, expert_steps = collect_expert_episode(
                        env, agent, max_steps=500)
                    expert_steps_total += expert_steps
                except Exception as e:
                    tqdm.write(f"[DAgger] expert episode failed: {e}")
                    continue
            # 触发几次 SAC 更新，让新样本被学习
            for _ in range(4):
                agent.train()
            if ep % (expert_replay_interval * 10) == 0:
                tqdm.write(
                    f"[DAgger] ep {ep}: expert replay "
                    f"{expert_steps_total} steps stored into buffer"
                )

        if log_episode_detail and step_history:
            tqdm.write(f"\n===== Episode {ep} Detail (total steps: {step}, "
                       f"GA episode={is_ga_episode}) =====")
            max_log = 100
            for h in step_history[:max_log]:
                tqdm.write(
                    f"Step {h['step']:3d}: {h['oil']} {h['action']} | "
                    f"T={h['trim']:6.3f} H={h['heel']:6.3f} GM={h['gm']:6.3f} "
                    f"S={h['maxsfp']:6.1f} B={h['maxbmp']:6.1f} | "
                    f"Ballast={h['ballast_moved']:6.2f} | R={h['reward_step']:7.2f}"
                )
            if len(step_history) > max_log:
                tqdm.write(f"... and {len(step_history)-max_log} more steps")

        if ep % 500 == 0:
            torch.save(agent.actor.state_dict(), save_dir / f"sac_actor_ep{ep}.pth")
            torch.save(agent.q1.state_dict(), save_dir / f"sac_critic_ep{ep}.pth")
            tqdm.write(f"Checkpoint saved at episode {ep}")

        if ep % 20 == 0:
            avg_comp_per_step = {}
            for key in comp_keys:
                total = 0.0
                total_steps = 0
                for entry in all_ep_components[-20:]:
                    total += entry['components'][key]
                    total_steps += entry['steps']
                avg_comp_per_step[key] = total / total_steps if total_steps > 0 else 0.0
            avg_total_per_step = np.mean([
                r / s for r, s in
                zip(all_rewards[-20:], [e['steps'] for e in all_ep_components[-20:]])
            ])
            ga_ratio_recent = np.mean([
                float(e['is_ga_episode']) for e in all_ep_components[-20:]
            ])
            comp_str = " | ".join([f"{k}={avg_comp_per_step[k]:.3f}" for k in comp_keys])
            tqdm.write(
                f"Ep {ep}: Avg Reward per step = {avg_total_per_step:.3f} | "
                f"guidance_prob={guidance_prob:.3f} | "
                f"alpha={agent.alpha:.4f} | "
                f"ga_ratio={ga_ratio_recent:.2f} | {comp_str}"
            )

        if ep % validation_interval == 0:
            validation = evaluate_policy(
                config, surrogate, agent, validation_orders,
                force_guidance=validation_force_guidance,
            )
            # 额外在 GA 序列上评估一遍。rho_safe 强依赖加载顺序（实测同一策略：
            # GA 序列 0.677 vs 随机序列 0.354），只看随机序列会低估策略、并把
            # 早停/选优推向错误方向。这里把两个分布的 rho_safe 分别报出来：
            #   mean_rho_safe       -> 随机序列（泛化参考）
            #   mean_rho_safe_ga    -> GA 序列（真正在优化的目标）
            validation_ga = None
            if validation_ga_orders:
                validation_ga = evaluate_policy(
                    config, surrogate, agent, validation_ga_orders,
                    force_guidance=validation_force_guidance,
                )
                validation['mean_rho_safe_ga'] = validation_ga['mean_rho_safe']
                validation['mean_moved_ga'] = validation_ga['mean_moved']
                validation['hard_failures_ga'] = validation_ga['total_hard_failures']
            # the same policy with no guidance term at inference: this is the figure the planning evaluator sees
            _pure_orders = validation_ga_orders or validation_orders
            if _pure_orders:
                validation_pure = evaluate_policy(
                    config, surrogate, agent, _pure_orders,
                    force_guidance=False, guidance_weight=0.0,
                )
                validation['mean_rho_safe_pure'] = validation_pure['mean_rho_safe']
                validation['hard_failures_pure'] = validation_pure['total_hard_failures']
                validation['mean_moved_pure'] = validation_pure['mean_moved']


            # 早停/选优主键：优先用 GA 序列上的 rho_safe。理由：rho_safe 强依赖
            # 加载顺序，且训练有 ga_seq_ratio 比例的 episode 就是在 GA 序列上；
            # 用随机序列做主键会把优化方向拉向"泛化到低上界分布"（实测上界仅
            # 0.354，而 GA 序列 0.677）。没有 GA 序列时才退回随机序列。
            primary_rho = validation.get('mean_rho_safe_ga')
            primary_hard = validation.get('hard_failures_ga')
            if primary_rho is None or primary_hard is None:
                primary_rho = validation['mean_rho_safe']
                primary_hard = validation['total_hard_failures']
            # The selection key. rho is a threshold, used here as the tie-breaker after
            # hard-failure count and above every violation measure, so a controller that avoids
            # the first crossing for longer is kept even when it violates harder when it does
            # fail. GA+GenericRL selects no checkpoint at all -- it saves the final actor -- and
            # beat this in every set measured. rl.selection_key makes the choice explicit:
            #   "rho"        previous behaviour
            #   "violation"  order by violation, so the kept actor violates least
            _sel_key = str(config.get("rl", {}).get("selection_key", "rho")).lower()
            _rho_key = primary_rho if _sel_key == "rho" else 0.0
            if _sel_key == "scalar":
                # Weighted sum shaped like the GA fitness, so the checkpoint targets what the pipeline
                # reports. Worst-case carries more weight than accumulated (50 vs 20), and cost is present
                # at 1e-3. Every term can trade against the others, which the lexicographic tuple below
                # does not allow: its first two keys are constant, so only terminal violation is live.
                _w = config.get("rl", {}).get("scalar_weights", {}) or {}
                _w_hard = float(_w.get("hard", 1500.0))
                _w_acc = float(_w.get("acc", 20.0))
                _w_max = float(_w.get("max", 50.0))
                _w_final = float(_w.get("final", 100.0))
                _c_cost = float(_w.get("cost", 1e-3))
                # divide by reference scales first: the three violation measures differ by two orders
                # of magnitude in raw units, so weighting them directly makes the largest one dominant
                # regardless of the weights written in the config.
                _s_acc = float(_w.get("scale_acc", 50.0))
                _s_max = float(_w.get("scale_max", 1.5))
                _s_final = float(_w.get("scale_final", 1.0))
                _s_cost = float(_w.get("scale_cost", 15.0))
                score = -(
                    _w_hard * primary_hard
                    + _w_acc * validation['mean_accumulated_violation'] / _s_acc
                    + _w_max * validation['mean_max_violation'] / _s_max
                    + _w_final * validation['mean_final_violation'] / _s_final
                    + _c_cost * validation['mean_moved'] / _s_cost
                )
            else:
                score = (
                    -primary_hard,
                    _rho_key,
                    -validation['mean_final_violation'],
                    -validation['mean_accumulated_violation'],
                    -validation['mean_max_violation'],
                    -validation['mean_moved'],
                    validation['mean_reward'],
                )
            if best_validation is None:
                best_score = None
            else:
                # 与上面的 score 用同一套主键（best_validation 里存过 GA 指标）
                b_rho = best_validation.get('mean_rho_safe_ga')
                b_hard = best_validation.get('hard_failures_ga')
                if b_rho is None or b_hard is None:
                    b_rho = best_validation['mean_rho_safe']
                    b_hard = best_validation['total_hard_failures']
                _b_rho_key = b_rho if _sel_key == "rho" else 0.0
                if _sel_key == "scalar":
                    best_score = -(
                        _w_hard * b_hard
                        + _w_acc * best_validation['mean_accumulated_violation'] / _s_acc
                        + _w_max * best_validation['mean_max_violation'] / _s_max
                        + _w_final * best_validation['mean_final_violation'] / _s_final
                        + _c_cost * best_validation['mean_moved'] / _s_cost
                    )
                else:
                    best_score = (
                        -b_hard,
                        _b_rho_key,
                        -best_validation['mean_final_violation'],
                        -best_validation['mean_accumulated_violation'],
                        -best_validation['mean_max_violation'],
                        -best_validation['mean_moved'],
                        best_validation['mean_reward'],
                    )

            ga_txt = ""
            if validation.get('mean_rho_safe_ga') is not None:
                ga_txt = (f" | rho_safe_ga={validation['mean_rho_safe_ga']:.3f}"
                          f" (hard_ga={validation.get('hard_failures_ga')})")
            tqdm.write(
                f"[Val ep {ep:4d}] guidance_prob={guidance_prob:.3f} | "
                f"alpha={agent.alpha:.4f} | "
                f"hard={validation['total_hard_failures']:2d} | "
                f"rho_safe={validation['mean_rho_safe']:.3f} | "
                f"final={validation['mean_final_violation']:.4f} | "
                f"acc={validation['mean_accumulated_violation']:.4f} | "
                f"max={validation['mean_max_violation']:.4f} | "
                f"moved={validation['mean_moved']:7.3f} | "
                f"rew={validation['mean_reward']:8.3f} | "
                f"feas={validation['feasible_rate']:.1%} | "
                f"no_improve={no_improve_count}{ga_txt}"
            )

            if best_score is None or score > best_score:
                best_validation = validation
                best_actor_state = {
                    k: v.detach().cpu().clone()
                    for k, v in agent.actor.state_dict().items()
                }
                best_critic_state = {
                    k: v.detach().cpu().clone()
                    for k, v in agent.q1.state_dict().items()
                }
                torch.save(best_actor_state, save_dir / 'sac_actor_best.pth')
                torch.save(best_critic_state, save_dir / 'sac_critic_best.pth')
                no_improve_count = 0
                tqdm.write(
                    f"  -> New best validation at ep {ep}: "
                    f"hard_fail={primary_hard}, "
                    f"rho_safe={primary_rho:.3f} "
                    f"(seq={'GA' if validation.get('mean_rho_safe_ga') is not None else 'random'}), "
                    f"rho_safe_random={validation['mean_rho_safe']:.3f}, "
                    f"viol_final={validation['mean_final_violation']:.4f}, "
                    f"viol_acc={validation['mean_accumulated_violation']:.4f}, "
                    f"ballast={validation['mean_moved']:.3f}, "
                    f"reward={validation['mean_reward']:.2f}"
                )
            elif ep >= early_stop_threshold:
                no_improve_count += 1
                if no_improve_count >= patience:
                    tqdm.write("\n" + "=" * 60)
                    tqdm.write(f"Early stopping at episode {ep}")
                    tqdm.write(f"  patience = {patience}, no_improve_count = {no_improve_count}")
                    tqdm.write(f"  validation_interval = {validation_interval}")
                    tqdm.write(f"  early_stop_threshold = {early_stop_threshold}")
                    tqdm.write(f"  guidance_prob at stop = {guidance_prob:.3f}")
                    tqdm.write(f"  alpha at stop = {agent.alpha:.4f}")
                    tqdm.write("\n--- Best validation (saved model) ---")
                    tqdm.write(
                        f"  feasible_rate             = {best_validation['feasible_rate']:.4f}\n"
                        f"  total_hard_failures       = {best_validation['total_hard_failures']}\n"
                        f"  mean_rho_safe             = {best_validation['mean_rho_safe']:.4f}\n"
                        f"  mean_final_violation      = {best_validation['mean_final_violation']:.6f}\n"
                        f"  mean_accumulated_violation= {best_validation['mean_accumulated_violation']:.6f}\n"
                        f"  mean_max_violation        = {best_validation['mean_max_violation']:.6f}\n"
                        f"  mean_moved                = {best_validation['mean_moved']:.4f}\n"
                        f"  mean_reward               = {best_validation['mean_reward']:.4f}"
                    )
                    tqdm.write("=" * 60 + "\n")
                    break

    pbar.close()

    final_actor = best_actor_state or agent.actor.state_dict()
    final_critic = best_critic_state or agent.q1.state_dict()
    torch.save(final_actor, config['model_paths']['rl_actor'])
    torch.save(final_critic, config['model_paths']['rl_critic'])

    # Also keep the actor as it stands when training ends, with no selection applied. GA+GenericRL keeps
    # exactly this one and beat the selected checkpoint in every set measured; writing both makes the two
    # comparable within one run rather than across two training scripts.
    torch.save(agent.actor.state_dict(), save_dir / 'sac_actor_final.pth')
    torch.save(agent.q1.state_dict(), save_dir / 'sac_critic_final.pth')

    round_actor_path = save_dir / f"sac_actor_round{round_idx}.pth"
    round_critic_path = save_dir / f"sac_critic_round{round_idx}.pth"
    torch.save(final_actor, round_actor_path)
    torch.save(final_critic, round_critic_path)

    print(f"[Round {round_idx}] Best validation model saved to {save_dir}: {best_validation}")
    print(f"[Round {round_idx}] Round-specific checkpoint: {round_actor_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--round-idx", type=int, default=0)
    parser.add_argument("--config", type=str, default="config_ver1.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    train_rl(config, resume_path=args.resume_from, round_idx=args.round_idx)