# DQN vs Double DQN - LunarLander对比实验

对比DQN和Double DQN在LunarLander环境中的表现差异。

## 环境：LunarLander

月球着陆器任务，比CartPole更有挑战性。

| 属性 | 值 |
|:---|:---|
| 状态维度 | 8（x, y坐标、速度、角度、角速度等） |
| 动作数 | 4（无操作、左引擎、主引擎、右引擎） |
| 目标 | 安全降落在月球表面 |
| 成功着陆 | 150-200分 |
| 一般着陆 | 50-100分 |
| 坠毁 | -100分左右 |

## 算法对比

| 算法 | 核心公式 | 改进点 |
|:---|:---|:---|
| DQN | `target = r + γ * max Q_target(s')` | 基础算法 |
| Double DQN | `target = r + γ * Q_target(s', argmax Q(s'))` | 解耦选择和评估，减少Q值高估 |

**为什么Double DQN更好？**

DQN用同一个网络（目标网络）同时选择动作和评估Q值，会产生系统性高估。Double DQN用Q网络选择动作，用目标网络评估，解耦了这两个过程。

## 使用方法

```bash
python compare_lunar.py
```

训练约10-15分钟，会打印两个算法的实时对比进度。

## 预期结果

Double DQN通常表现更稳定，平均分更高：

```
算法            最佳奖励    最后100平均
--------------------------------------
DQN              180.0        120.5
Double DQN       195.0        145.2
```

## 文件说明

```
compare_lunar.py  # 对比训练脚本
outputs/          # 保存训练好的模型
├── lunar_dqn.pt
└── lunar_double_dqn.pt
```

## 参考

- Mnih et al. (2015). Human-level control through deep reinforcement learning. Nature.
- Hasselt et al. (2016). Deep Reinforcement Learning with Double Q-learning. AAAI.
