import torch
import torch.nn as nn
from torchrl.envs import EnvBase
from torchrl.envs.utils import check_env_specs
from torchrl.data import TensorDict, TensorSpec, UnboundedContinuousTensorSpec
from src.Game import Game 
from src.Player import Player
from src.CNNAgent import CNNAgent
from src.Hexbot import CNNBot
from src.Colour import Colour
import random

# TODO CREATE ENVIRONMENT TO MATCH HEXGAME 

class TicTacToeEnv(EnvBase):
    def __init__(self, bot_brain: nn.Module):
        super().__init__()

        # Board is a 3×3 grid flattened → 9 cells, each in {-1, 0, 1}
        # 0 = empty, 1 = agent, -1 = opponent
        self.observation_spec = UnboundedContinuousTensorSpec(shape=(9,))

        # Action is index 0–8 (cell to place mark)
        self.action_spec = TensorSpec(shape=(), dtype=torch.int64)

        self.reward_spec = UnboundedContinuousTensorSpec(shape=(1,))
        self.done_spec = TensorSpec(shape=(1,), dtype=torch.bool)

        self.board = None
        self.bot_brain = bot_brain
        # self.current_player = 1  # agent is always 1
        # I think we need to flip a coin for whether our bot goes first or second. 
        is_p1 = random.choice([True, False])
        self.game = Game(player1=CNNAgent(Colour.RED,self.bot_brain), player2=CNNAgent(Colour.BLUE,self.bot_brain))
        if not is_p1:
            # We have to play a move from the opponent in this case, which is FUN. 
            self.learning_agent = self.game.player2
            self.game._turn +=1
            move = self.game.player1.make_move(self.game._turn, board=self.game.board, opp_move=None)
            self.game._make_move(move)
            self.player2.normal_board.update_board_state(move, Colour.RED)
            self.board = self.player2.normal_board.get_board()
            # I'm not sure if this is all that is needed to play out this move.
        else:
            self.learning_agent = self.game.player1
            
        check_env_specs(self)

    def _reset(self, tensordict):
        self.board = torch.zeros(9)
        return TensorDict({
            "obs": self.board.clone(),
        }, batch_size=[])

    def _step(self, tensordict):
        move_probs = tensordict["move_prob"]
        self.game._turn += 1 # This is how the game class handles things. It just increases the turn before moves are taken.
        # It also increases each player's move number, so they'll count each move that they make, which seems weird with swaps, but it's never used, at least in our implementation.
        # invalid move
        if self.board[action] != 0:
            reward = torch.tensor([-1.0])  # penalty
            done = torch.tensor([True])
            return TensorDict({
                "next_obs": self.board.clone(),
                "reward": reward,
                "done": done,
            }, [])

        # Agent move
        self.board[action] = 1

        # Check win/draw
        won, draw = self._check_game_end(self.board)
        if won:
            return TensorDict({
                "next_obs": self.board.clone(),
                "reward": torch.tensor([1.0]),
                "done": torch.tensor([True]),
            }, [])

        if draw:
            return TensorDict({
                "next_obs": self.board.clone(),
                "reward": torch.tensor([0.0]),
                "done": torch.tensor([True]),
            }, [])

        # Opponent random move. TODO, change this to get the move from the opponent bot/agent we use.
        empty = (self.board == 0).nonzero().squeeze(1)
        if len(empty) > 0:
            opp_action = empty[torch.randint(len(empty), ())]
            self.board[opp_action] = -1

        won, draw = self._check_game_end(self.board)
        if won:
            return TensorDict({
                "next_obs": self.board.clone(),
                "reward": torch.tensor([-1.0]),
                "done": torch.tensor([True]),
            }, [])

        if draw:
            return TensorDict({
                "next_obs": self.board.clone(),
                "reward": torch.tensor([0.0]),
                "done": torch.tensor([True]),
            }, [])

        # Continue the game
        return TensorDict({
            "next_obs": self.board.clone(),
            "reward": torch.tensor([0.0]),
            "done": torch.tensor([False]),
        }, [])

    def _check_game_end(self, board):
        board = board.reshape(3, 3)
        lines = []

        lines.extend(list(board))                # rows
        lines.extend(list(board.T))              # columns
        lines.append(board.diagonal())           # diag
        lines.append(torch.flip(board, [1]).diagonal())  # other diag

        for line in lines:
            if torch.all(line == 1):
                return True, False
            if torch.all(line == -1):
                return True, False

        if torch.all(board != 0):
            return False, True

        return False, False




# TODO WRAP BOT INTO CALLABLE POLICY
from torch.distributions import Categorical
bot_brain = CNNBot(4)


def policy(td):
    board = td["obs"]
    logits, val = bot_brain(board)
    dist = Categorical(logits=logits)
    action = dist.sample()
    return td.set("action", action)


# TODO PPO LOSS AND ADVANTAGE

from torchrl.objectives.ppo import ClipPPOLoss
from torchrl.objectives.value import GAE

gamma = 0.99
lmbda = 0.95

adv = GAE(
    gamma=gamma,
    lmbda=lmbda,
    value_key="value",
    reward_key="reward",
    done_key="done"
)

loss_module = ClipPPOLoss( # Need to do the multi-head thing here
    actor=policy_module,
    critic=policy_module,
    critic_coef=0.5,
    entropy_bonus=0.01,
    clip_epsilon=0.2,
)


# TODO CREATE COLLECTOR

from torchrl.collectors import SyncDataCollector

env = TicTacToeEnv(bot_brain=bot_brain)

collector = SyncDataCollector(
    env,
    policy,
    frames_per_batch=100,
    total_frames=40_000,
)

from torchrl.data import TensorDictReplayBuffer, LazyMemmapStorage

rb = TensorDictReplayBuffer(
    storage=LazyMemmapStorage(10_000)  # Enough for a few batches
)

# TODO CREATE TRAINING LOOP

optimizer = torch.optim.Adam(bot_brain.parameters(), lr=3e-4)
for batch in collector:
    # batch contains obs, action, reward, next_obs, done

    # Compute value estimates for advantage
    with torch.no_grad():
        batch = bot_brain(batch)
        batch = adv(batch)

    # Store in replay buffer
    rb.add(batch)

    # PPO typically does multiple epochs over same batch
    for _ in range(4):       # PPO epochs
        sub_batch = rb.sample(200)   # minibatch size

        # Compute PPO loss
        loss_td = loss_module(sub_batch)

        loss = (
            loss_td["loss_objective"]
            + loss_td["loss_critic"]
            + loss_td["loss_entropy"]
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("Loss:", loss.item())
