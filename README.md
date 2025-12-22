# Hex Bot – AI and Games Coursework

This repository contains our AI and Games coursework project, where we were given an implementation of the Hex board game and tasked with designing and training our own competitive Hex-playing AI agent.

Our approach combines deep reinforcement learning, search-based opponents, and domain-specific heuristics to produce a strong and efficient Hex bot.

---

### 🧠 Project Overview

Our Hex bot is based on a Convolutional Neural Network (CNN) with residual blocks, inspired by modern game-playing agents (e.g. AlphaZero-style architectures).

The network has two output heads:

- Policy Head
    Outputs a probability distribution over all legal moves.

- Value Head
    Predicts the expected outcome of the current board state.

To train the model, we use Proximal Policy Optimization (PPO) and train via self-play as well as against a variety of baseline opponents.

---

### 🎯 Training Setup

The bot is trained against a mixture of opponents to improve robustness:
- Self-play
- Random agent
- Minimax agent
- Monte Carlo Tree Search (MCTS) agent

**Training Command**
```bash
python -m src.BotTrainer.py --modelPath <optional_checkpoint_path>
```
- `--modelPath` (optional) 
    Path to the most recent checkpoint to resume training.
    Checkpoints are saved as:
```bash
checkpoint_<iteration_number>.pth
```

---

### ♟️ Game Enhancements & Heuristics
To improve performance and reduce unnecessary training complexity, we integrated several handcrafted strategies alongside learning:

- Opening move database
- Swap move probability board
    Determines whether the bot should perform a swap move.

- Tactical heuristics
    - Detecting wins in 1 or 2 moves
    - Blocking opponent wins in 1 move
    - Handling multi-threat scenarios

These heuristics allow the bot to handle obvious tactical situations without having to learn them purely through reinforcement learning.

---

### ▶️ Playing a Game

You can run a game of Hex between two agents using:
```bash
python Hex.py \
  -p1 "agents.Group022.CNNAgent CNNAgent" \
  -p2 "agents.MCTSAgentv2.MCTSAgentv2 MCTSAgent"
```

**Agent Format**
Each player argument follows the format:
```bash
"<python.module.path ClassName>"
```
- The module path uses dot notation (Python import style)
- The class name is the agent class to instantiate

--- 

### 📦 Requirements
All required dependencies are listed in:
```bash
requirements.txt
```

Install using:
```bash
pip install -r requirements.txt
```

---

### 👥 Contributors

The victims of torchrl:

<p align="center">
    <a href="https://github.com/OWNER/REPO/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=blakeldridge/PPOHexBot" />
    </a>
</p>

---