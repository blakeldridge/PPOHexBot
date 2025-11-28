from Hexbot import CNNBot
import multiprocessing
from Game import Game
from CNNAgent import CNNAgent
import numpy as np
from Colour import Colour
from NormalisedBoard import NormalisedBoard
import torch

class BotTrainer:
    def __init__(self, parallel_games):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.bot_brain = CNNBot(4)
        self.bot_brain.to(self.device)
        self.player1 = CNNAgent("red", self.bot_brain)
        self.player2 = CNNAgent("blue", self.bot_brain)
        self.parallel_games = parallel_games
        self.batch_size = 512

        self.discount_factor = 1.0
        self.smoothing_factor = 0.96
        self.eps = 0.15
        self.c1 = 0.5
        self.c2 = 0.01
        self.max_norm = 0.5

        self.optimizer = torch.optim.Adam(self.bot_brain.parameters(), lr=3e-4)

    def play_games(self):
        games = [Game(CNNAgent("red", self.bot_brain), CNNAgent("blue", self.bot_brain)) for _ in range(self.parallel_games)]

        # form : (state, action, log_prob, value, reward, )
        experiences = [{"boards":[], "actions":[], "log_probs":[], "values":[], "rewards":[], "done":[], "entropy":[]} for _ in range(self.parallel_games)]
        keys = experiences[0].keys()

        self.bot_brain.eval()
        for i in range(self.batch_size):
            for index, game in enumerate(games):
                # get board state
                board = game.board()
                turn = game.turn()

                # pass turn if board already finished
                if board.has_ended():
                    continue

                # get current player
                current_player = game.current_player

                m = game.player1.make_move()

                # encode board
                # TODO implement this function

                # moved into the cnnagent
                # board_tensor = normalised_boards[index].get_board()

                # pred, val = self.bot_brain(board_tensor)
                
                # # TODO probably good to mask illegal moves here
                # pred = Utilities.mask_illegal(pred)

                # # calculate entropy at each board state for loss
                # probs = torch.softmax(pred, dim=-1)
                # dist = torch.distributions.Categorical(probs)

                # action = dist.sample()
                # log_prob = dist.log_prob(action)

                # # TODO implement this function
                # move = Utilities.index_to_move(action.item())

                # make move
                game._make_move(move)

                new_board = game.board()

                reward = 0
                done = new_board.has_ended()
                if done:
                    # TODO check if this is how it works (by colour)
                    reward = 1 if new_board.winner() == current_player else -1

                # records experience
                experiences[index]["boards"].append(board_tensor.squeeze(0))
                experiences[index]["actions"].append(action.item())
                experiences[index]["log_probs"].append(torch.stack(log_prob).squeeze(-1).to(self.device))
                experiences[index]["values"].append(val.detach().squeeze())
                experiences[index]["rewards"].append(reward)
                experiences[index]["dones"].append(done)

                # TODO make player 2 play (same bot but just make it move)

        return experiences
    
    def compute_gae(self, rewards, values, dones):
        T = len(rewards)

        # Append a bootstrap value
        values = values + [0.0]

        # deltas
        deltas = [0] * T
        for t in range(T):
            next_nonterminal = 1 - dones[t]
            deltas[t] = rewards[t] + self.discount_factor * values[t+1] * next_nonterminal - values[t]

        # advantages
        advantages = [0] * T
        gae = 0
        for t in reversed(range(T)):
            next_nonterminal = 1 - dones[t]
            gae = deltas[t] + self.discount_factor * self.smoothing_factor * next_nonterminal * gae
            advantages[t] = gae

        returns = [advantages[t] + values[t] for t in range(T)]

        return returns, advantages

    def train(self):
        # run for just one batch (testing purposes)
        experiences = self.play_games()

        self.bot_brain.train()

        boards = torch.stack([b for g in experiences for b in g["boards"]]).to(self.device)
        actions = torch.tensor([a for g in experiences for a in g["actions"]], device=self.device)
        old_log_probs = torch.stack([lp for g in experiences for lp in g["log_probs"]]).to(self.device)
        rewards = [g["rewards"] for g in experiences]
        dones = [g["dones"] for g in experiences]
        values = [g["values"] for g in experiences]

        # Compute GAE
        returns, advantages = self.compute_gae(values, rewards, dones)

        # run network on same boards
        preds, new_values = self.bot_brain(boards)
        probs = torch.softmax(preds, dim=-1)
        dist = torch.distributions.Categorical(probs)
        new_log_probs = dist.log_prob(actions)

        # compute ratio
        ratio = torch.exp(new_log_probs - old_log_probs)

        # compute PPO loss parts
        policy_loss = -torch.mean(torch.min(ratio * advantages, torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * advantages))
        value_loss = torch.mean((returns - new_values.squeeze()) ** 2)
        entropy_bonus = torch.mean(dist.entropy())

        # compute PPO loss
        ppo_loss = policy_loss + self.c1 * value_loss - self.c2 * entropy_bonus

        # Backprop
        self.optimizer.zero_grad()
        ppo_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.bot_brain.parameters(), self.max_norm)
        self.optimizer.step()