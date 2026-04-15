"""
Double DQN - LunarLander
作者: Kunhao-Yang

单独训练Double DQN算法解决LunarLander任务。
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

# ============ Double DQN智能体 ============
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

# ============ 训练 ============
def train():
    env = gym.make('LunarLander-v3')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DoubleDQNAgent(state_dim, action_dim)
    
    rewards_history = []
    best_reward = -float('inf')
    
    print("=" * 60)
    print("训练 Double DQN - LunarLander")
    print("=" * 60)
    print(f"状态维度: {state_dim}, 动作数: {action_dim}")
    print("=" * 60)
    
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
        
        if (episode + 1) % 20 == 0:
            avg_reward = np.mean(rewards_history[-50:])
            print(f"Episode {episode+1:4d} | "
                  f"Reward: {episode_reward:7.1f} | "
                  f"Avg(50): {avg_reward:7.1f} | "
                  f"Best: {best_reward:7.1f} | "
                  f"Epsilon: {agent.epsilon:.3f}")
    
    env.close()
    
    # 保存模型
    os.makedirs("outputs", exist_ok=True)
    torch.save(agent.q_net.state_dict(), "outputs/double_dqn_lunar.pt")
    
    print()
    print("=" * 60)
    print(f"训练完成! 最佳奖励: {best_reward:.1f}")
    print(f"最后100回合平均: {np.mean(rewards_history[-100:]):.1f}")
    print("模型已保存到 outputs/double_dqn_lunar.pt")
    print("=" * 60)
    
    return rewards_history

# ============ 测试 ============
def test(model_path="outputs/double_dqn_lunar.pt", episodes=5):
    env = gym.make('LunarLander-v3', render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DoubleDQNAgent(state_dim, action_dim)
    agent.q_net.load_state_dict(torch.load(model_path, weights_only=True))
    agent.epsilon = 0
    
    print("测试训练好的模型 (观看窗口动画)...")
    
    for episode in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        
        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            state = next_state
            
            if terminated or truncated:
                break
        
        print(f"Test Episode {episode+1}: Reward = {episode_reward:.1f}")
    
    env.close()

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test()
    else:
        train()
