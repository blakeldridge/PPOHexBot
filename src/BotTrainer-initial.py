from Hexbot import CNNBot
import multiprocessing
from Utilities import Utilities
from Game import Game
from CNNAgent import CNNAgent
import numpy as np
from Colour import Colour
import torch

class BotTrainer:
    def __init__(self, parallel_games):
        self.bot_brain = CNNBot(4)
        self.player1 = CNNAgent("red", self.bot_brain)
        self.player2 = CNNAgent("blue", self.bot_brain)
        self.parallel_games = parallel_games
        self.batch_size = 512

        self.discount_factor = 1.0
        self.smoothing_factor = 0.96
        self.eps = 0.15
        self.c1 = 0.5
        self.c2 = 0.01

        self.optimizer = torch.optim.Adam()

    def play_games(self):
        games = [Game(self.player1, self.player2) for _ in self.parallel_games]

        # form : (state, action, log_prob, value, reward, )
        experiences = [{"boards":[], "actions":[], "log_probs":[], "values":[], "rewards":[], "done":[], "entropy":[]} for _ in range(self.parallel_games)]
        keys = experiences[0].keys()

        self.bot_brain.train()
        for i in range(self.batch_size):
            for index, game in enumerate(games):
                # get board state
                board = game.board()
                turn = game.turn()

                # pass turn if board already finished
                if board.has_ended():
                    continue

                # convert turn to colour
                # TODO CHECK IF THIS IS CORRECT
                if turn % 2 == 0:
                    colour = Colour.RED
                else:
                    colour = Colour.BLUE

                # encode board
                # TODO implement this function
                board_tensor = Utilities.encode(board)
                pred, val = self.bot_brain(board_tensor)
                
                # TODO add softmax function
                # calculate entropy at each board state for loss
                probs = softmax(pred)
                entropy = -np.sum(probs * np.log(probs + 1e-8))

                # TODO implement this function
                action_index = Utilities.get_best_valid_move_index(pred)
                log_prob = np.log(pred[action_index])

                move = Utilities.get_best_valid_move(pred)

                # make move
                game._make_move(move)

                new_board = game.board()

                done = False
                reward = 0

                if new_board.has_ended():
                    done = True
                    if board.get_winner() == colour:
                        reward = 1
                    else:
                        reward = -1

                # records experience
                step_exp = (board, action_index, log_prob, val.item(), reward, done, entropy) 
                for i in range(len(step_exp)):
                    key = keys[i]
                    val = step_exp[i]
                    experiences[index][key].append(val)

                experiences[index].append(step_exp)

        return experiences
    
    def train(self):
        self.bot_brain.train()
        # run for just one batch (testing purposes)
        experiences = self.play_games()
        rtgs = []
        advs = []
        for game in experiences:
            # calculate GAE backward from final state
            # store GAE for each experience
            return_to_go = 0
            gae = 0
            game_length = len(game["boards"])
            for i in range(game_length):
                step = game_length - (i + 1)
                return_to_go += self.discount_factor**step * game["rewards"][step]
                delta = return_to_go + self.discount_factor * game["rewards"][step + 1] - game["rewards"][step]

                gae += self.discount_factor**step * self.smoothing_factor**step * delta
                
                rtgs.append(return_to_go)
                advs.append(gae)

        # compute PPO loss
        rtgs = np.array(rtgs)
        advs = np.array(advs)
        values = np.array([v for game in experiences for v in game["values"]])
        rewards = np.array([r for game in experiences for r in game["rewards"]])
        entropy = np.array([e for game in experiences for e in game["entropy"]])

        policy_loss = np.min(rtgs * advs, np.clip(rtgs, 1 - self.eps, 1 + self.eps) * advs)
        value_loss = np.mean((values - rewards) ** 2)
        entropy_bonus = np.mean(entropy)

        # TODO ensure this is a bot brain tensor to backward propagate
        ppo_loss = np.mean(policy_loss + self.c1 * value_loss - self.c2 * entropy_bonus)

        # Backprop
        self.optimizer.zero_grad()
        ppo_loss.backward()
        self.optimizer.step()