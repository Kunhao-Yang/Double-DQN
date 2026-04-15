"""
DQN vs Double DQN 对比实验 - LunarLander环境
作者: Kunhao-Yang

LunarLander比CartPole更难：
- 状态维度：8（位置、速度、角度、角速度等）
- 动作数：4（无操作、左引擎、主引擎、右引擎）
- 目标：安全降落在月球表面
- 成功着陆：100-200分
- 坠毁：-100分

这个环境更能看出Double DQN的优势。
"""

import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import numpy as np
import random
from collections import deque
import os

# ============ 超参数 ============
BATCH_SIZE = 64
GAMMA = 0.99
LR = 1e-3
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995
MEMORY_SIZE = 50000
TARGET_UPDATE = 10
MAX_EPISODES = 1000

# ============ Q网络 ============
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# ============ 经验回放 ============
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32)
        )
    
    def __len__(self):
        return len(self.buffer)

# ============ DQN Agent ============
class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        self.q_net = QNetwork(state_dim, action_dim)
        self.target_net = QNetwork(state_dim, action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=LR)
        self.memory = ReplayBuffer(MEMORY_SIZE)
        self.epsilon = EPSILON_START
    
    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_tensor)
        return q_values.argmax().item()
    
    def update(self):
        if len(self.memory) < BATCH_SIZE:
            return 0.0
        
        states, actions, rewards, next_states, dones = self.memory.sample(BATCH_SIZE)
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            # DQN: 目标网络直接取max
            max_next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + GAMMA * max_next_q * (1 - dones)
        
        loss = nn.MSELoss()(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
    
    def update_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())
    
    def decay_epsilon(self):
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

# ============ Double DQN Agent ============
class DoubleDQNAgent:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        self.q_net = QNetwork(state_dim, action_dim)
        self.target_net = QNetwork(state_dim, action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=LR)
        self.memory = ReplayBuffer(MEMORY_SIZE)
        self.epsilon = EPSILON_START
    
    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_tensor)
        return q_values.argmax().item()
    
    def update(self):
        if len(self.memory) < BATCH_SIZE:
            return 0.0
        
        states, actions, rewards, next_states, dones = self.memory.sample(BATCH_SIZE)
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        with torch.no_grad():
            # Double DQN: Q网络选动作，目标网络评估
            best_actions = self.q_net(next_states).argmax(1)
            max_next_q = self.target_net(next_states).gather(1, best_actions.unsqueeze(1)).squeeze(1)
            target_q = rewards + GAMMA * max_next_q * (1 - dones)
        
        loss = nn.MSELoss()(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
    
    def update_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())
    
    def decay_epsilon(self):
        self.epsilon = max(EPSILON_END, self.epsilon * EPSILON_DECAY)

# ============ 训练函数 ============
def train_agent(agent, name, env):
    rewards_history = []
    best_reward = -float('inf')
    
    for episode in range(MAX_EPISODES):
        state, _ = env.reset()
        episode_reward = 0
        
        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.memory.push(state, action, reward, next_state, done)
            agent.update()
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        if episode % TARGET_UPDATE == 0:
            agent.update_target()
        
        agent.decay_epsilon()
        rewards_history.append(episode_reward)
        
        if episode_reward > best_reward:
            best_reward = episode_reward
        
        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(rewards_history[-50:])
            print(f"[{name}] Episode {episode+1:4d} | "
                  f"Reward: {episode_reward:7.1f} | "
                  f"Avg(50): {avg_reward:7.1f} | "
                  f"Best: {best_reward:7.1f} | "
                  f"Eps: {agent.epsilon:.3f}")
    
    return rewards_history, best_reward

# ============ 主函数：对比实验 ============
def main():
    print("=" * 60)
    print("DQN vs Double DQN 对比实验 - LunarLander")
    print("=" * 60)
    print()
    
    env = gym.make('LunarLander-v3')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"状态维度: {state_dim}, 动作数: {action_dim}")
    print()
    
    # 训练 DQN
    print("-" * 60)
    print("训练 DQN...")
    print("-" * 60)
    dqn_agent = DQNAgent(state_dim, action_dim)
    dqn_rewards, dqn_best = train_agent(dqn_agent, "DQN", env)
    
    print()
    
    # 训练 Double DQN
    print("-" * 60)
    print("训练 Double DQN...")
    print("-" * 60)
    double_agent = DoubleDQNAgent(state_dim, action_dim)
    double_rewards, double_best = train_agent(double_agent, "DoubleDQN", env)
    
    env.close()
    
    # 结果汇总
    print()
    print("=" * 60)
    print("对比结果")
    print("=" * 60)
    print(f"{'算法':<15} {'最佳奖励':>10} {'最后100平均':>12}")
    print("-" * 60)
    print(f"{'DQN':<15} {dqn_best:>10.1f} {np.mean(dqn_rewards[-100:]):>12.1f}")
    print(f"{'Double DQN':<15} {double_best:>10.1f} {np.mean(double_rewards[-100:]):>12.1f}")
    print("=" * 60)
    
    # 保存模型
    os.makedirs("outputs", exist_ok=True)
    torch.save(dqn_agent.q_net.state_dict(), "outputs/lunar_dqn.pt")
    torch.save(double_agent.q_net.state_dict(), "outputs/lunar_double_dqn.pt")
    print("模型已保存到 outputs/")
    
    # 简单结论
    dqn_avg = np.mean(dqn_rewards[-100:])
    double_avg = np.mean(double_rewards[-100:])
    
    print()
    if double_avg > dqn_avg + 10:
        print("结论: Double DQN 明显优于 DQN")
    elif double_avg > dqn_avg:
        print("结论: Double DQN 略优于 DQN")
    else:
        print("结论: 两者差异不大，可能需要更长的训练")

if __name__ == "__main__":
    main()
