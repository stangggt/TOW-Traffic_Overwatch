# DQN imports (PyTorch)
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple
import numpy as np
import random
import config

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

# --------------------------
# DQN hyperparameters
# --------------------------
# These are intentionally conservative to allow training in real time.
DEVICE = torch.device("cpu")
STATE_SIZE = 4
ACTION_SIZE = 4   # FIX: Was 2. Must match the 4 actions defined in the simulation logic.
HIDDEN = 64
LR = 1e-3
GAMMA = 0.99
BATCH_SIZE = 64
REPLAY_CAPACITY = 20000
TARGET_UPDATE_STEPS = 200    # steps between target net updates
TRAIN_EVERY = 4              # train every N phase transitions
EPS_START = 0.45
EPS_END = 0.05
EPS_DECAY = 1e-4             # per-step decay

# --------------------------
# DQN implementation
# --------------------------
class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.buffer)

class QNetwork(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )

    def forward(self, x):
        return self.net(x)

class DQNAgent:
    def __init__(self, state_size=STATE_SIZE, action_size=config.ACTION_SIZE, lr=LR, device=DEVICE):
        self.device = device
        self.state_size = state_size
        self.action_size = action_size
        self.policy_net = QNetwork(state_size, action_size).to(self.device)
        self.target_net = QNetwork(state_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(REPLAY_CAPACITY)
        self.steps_done = 0
        self.gamma = GAMMA
        self.batch_size = BATCH_SIZE
        self.train_every = TRAIN_EVERY
        self.target_update_steps = TARGET_UPDATE_STEPS

    def select_action(self, state_np, epsilon):
        # state_np: numpy array shape (state_size,)
        if random.random() < epsilon:
            return random.randrange(self.action_size)
        with torch.no_grad():
            st = torch.tensor(state_np, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.policy_net(st)
            return int(torch.argmax(q[0]).item())

    def store_transition(self, state, action, reward, next_state, done):
        self.replay.push(np.array(state, dtype=np.float32),
                         np.int64(action),
                         np.float32(reward),
                         np.array(next_state, dtype=np.float32),
                         np.bool_(done))
        self.steps_done += 1

    def train_step(self):
        if len(self.replay) < 16:
            return  # wait until buffer is a bit populated
        if self.steps_done % self.train_every != 0:
            return
        batch = self.replay.sample(self.batch_size)
        states = torch.tensor(np.stack(batch.state), dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch.action, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards = torch.tensor(batch.reward, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(np.stack(batch.next_state), dtype=torch.float32, device=self.device)
        dones = torch.tensor(batch.done, dtype=torch.float32, device=self.device).unsqueeze(1)

        # compute Q(s,a)
        q_values = self.policy_net(states).gather(1, actions)

        # compute target: r + gamma * max_a' Q_target(next_s,a') * (1-done)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target = rewards + (1.0 - dones) * (self.gamma * next_q)

        criterion = nn.MSELoss()
        loss = criterion(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        # clip gradients a bit
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 5.0)
        self.optimizer.step()

        # periodic target network update
        if self.steps_done % self.target_update_steps == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())