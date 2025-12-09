from numpy import average
import torch
import torch.nn as nn
from torchrl.envs import EnvBase
from torchrl.envs.utils import check_env_specs
from tensordict import TensorDict
from torch.distributions import Categorical
from torchrl.objectives.ppo import ClipPPOLoss
from torchrl.objectives.value import GAE
from torchrl.collectors import SyncDataCollector
from torchrl.data import TensorDictReplayBuffer, LazyMemmapStorage, TensorSpec, UnboundedContinuousTensorSpec, BoundedTensorSpec
from tensordict.nn import InteractionType
import tensordict

from src.Move import Move
from src.Game import Game 
from src.Player import Player
from src.CNNAgent import CNNAgent
from src.Hexbot import CNNBot
from src.Colour import Colour
import random
from src.agent.naive_agent.native_agent import NaiveAgent
from src.agent.mcts_agent.mcts_agent import MCTSAgent
from src.agent.swapper_agent.swapper_agent import SwapperAgent

device = torch.accelerator.current_accelerator()
if device == None:
    device = "cpu"

class HexEnv(EnvBase):
    def __init__(self, bot_brain):
        super().__init__()

        # Board is a 3×3 grid flattened → 9 cells, each in {-1, 0, 1}
        # 0 = empty, 1 = agent, -1 = opponent
        self.observation_spec = UnboundedContinuousTensorSpec(shape=(1,11,11), dtype=torch.float32) # Shape of 1,11,11, because we'll be passing boards with only 1 channel (for the CNN)

        # Action is index 0–8 (cell to place mark)
        self.action_spec = UnboundedContinuousTensorSpec(shape=(121,), dtype=torch.float32)

        self.reward_spec = UnboundedContinuousTensorSpec(shape=(1,))
        self.done_spec = BoundedTensorSpec(low=0, high=1, shape=(1,), dtype=torch.bool)

        self.board = None
        self.opp_move = None
        self.bot_brain = bot_brain
        # self.current_player = 1  # agent is always 1
        # I think we need to flip a coin for whether our bot goes first or second. 
        self.is_p1 = True #random.choice([True, False])
        self.__handle_game_initialisation()
            
        check_env_specs(self)

    def _set_seed(self, seed):
        pass

    def __handle_game_initialisation(self):
        self.game = Game(player1=CNNAgent(Colour.RED,self.bot_brain), player2=SwapperAgent(Colour.BLUE)) # TODO: Change this so that there's actual randomness.
        if not self.is_p1:
            # We have to play a move from the opponent in this case, which is FUN. 
            self.learning_agent = self.game.player2
            self.game._turn +=1
            move = self.game.player1.make_move(self.game._turn, board=self.game.board, opp_move=None)
            self.opp_move = move
            self.game._make_move(move)
            self.player2.normal_board.update_board_state(move, Colour.RED, Colour.BLUE, self.game._turn) # During training, we have to keep on calling the update_board_state for our learning agent after the opponent makes their move.
            #I'm not sure this environment needs to track the board, might just be able to pull it out of this player.
            self.board = self.player2.normal_board.board # Not sure if we're using this one
        else:
            self.learning_agent = self.game.player1
    
    def _reset(self, td):
        #If I have to reset, then the main thing is resetting the board state
        # No clue what td would be passed into here.
        self.__handle_game_initialisation()
        our_player, _ = self.__get_player()
        return TensorDict({
            "observation":our_player.normal_board.board.clone()
        }, [])
    
    def __get_player(self):
        our_player = self.game.player1 if self.is_p1 else self.game.player2 
        opp_player = self.game.player2 if self.is_p1 else self.game.player1
        return our_player, opp_player

    def _step(self, td):
        action = td.get("action")
        if action is None:
            raise RuntimeError("Policy returned no 'action' in step() call.")
         # This is how the game class handles things. It just increases the turn before moves are taken.
        # It also increases each player's move number, so they'll count each move that they make, which seems weird with swaps, but it's never used, at least in our implementation.
        our_player, opp_player = self.__get_player()
        # our_player.turn += 1

        self.game._turn += 1
        normal_board = our_player.normal_board
        interaction_type = tensordict.nn.probabilistic.interaction_type()
        
        if interaction_type == InteractionType.DETERMINISTIC:
            move = normal_board.get_best_valid_move(action)
        else: # This is a load of things to mask out invalid move
            all_indices = torch.tensor(range(len(action)))
            move_list = normal_board.cell_id_to_coordinates(all_indices)
            moves_validity = normal_board.is_valid_move_core(move_list)
            mask = moves_validity == False
            normalised_action = action.clone()
            normalised_action[mask] = -torch.inf
            sampler = Categorical(logits=normalised_action)
            chosen_index = sampler.sample()
            chosen_index = chosen_index.reshape(1,1)
            coordinates = normal_board.cell_id_to_coordinates(chosen_index)
            coordinates = torch.squeeze(coordinates)
            move = Move(coordinates[0], coordinates[1])
        
        normal_board.update_board_state(move, our_player.colour)
        
        # move = our_player.make_move(self.game.turn,self.game.board,self.opp_move,train=True) # Honestly, could probably make opp_move an optional argument as well, it shouldn't do anything here
        if self.game.is_valid_move(move, self.game._turn, self.game._board):
            self.game._make_move(move)
            self.game.current_player = Colour.opposite(self.game.current_player)
        else:
            raise ValueError("our agent's move was invalid according to the game")
        
        # Check win/draw
        won = self.game.board.has_ended(our_player.colour)
        if won:
            return TensorDict({
                    "observation": our_player.normal_board.board.clone(),
                    "reward": torch.tensor([1.0]),
                    "done": torch.tensor([True]),
                }, [])

        # Opponent move
        self.game._turn += 1
        opp_move = opp_player.make_move(self.game.turn,self.game.board, move) # We're not training this one, so it can have its internal state lag behind a little.
        self.opp_move = opp_move # This tracking might just be unnecessary, we'll see if we find a better way around updating state.
        normal_board.update_board_state(opp_move, opp_player.colour)

        if self.game.is_valid_move(opp_move, self.game.turn, self.game.board):
            self.game._make_move(opp_move)
            self.game.current_player = Colour.opposite(self.game.current_player)
        else:
            raise ValueError("Opponent agent generated an invalid move.")
        

        lost = self.game.board.has_ended(opp_player.colour)
        if lost:
            return TensorDict({
                "observation": our_player.normal_board.board.clone(),
                "reward": torch.tensor([-1.0]),
                "done": torch.tensor([True]),
            }, [])

        else: #Carry on game, we can't draw in Hex
            return TensorDict({
                "observation": our_player.normal_board.board.clone(),
                "reward": torch.tensor([0.0]),
                "done": torch.tensor([False]),
            }, [])

# TODO WRAP BOT INTO CALLABLE POLICY
bot_brain = CNNBot(4).get_model()

def policy(td):
    # print("\n\n\n\n\n Debugging")
    
    # td = bot_brain(td)
    # td["observation"] = torch.unsqueeze(td["observation"].to(torch.float32),0)
    # Lets see if we actually need to unsqueeze these
    # print(td["observation"])
    td = bot_brain.get_policy_operator()(td)
    # print(td["action"])
    return td

# TODO PPO LOSS AND ADVANTAGE

gamma = 0.99
lmbda = 0.95
frames_per_batch = 10
total_frames = 100
num_epochs =10
sub_batch_size = 200
max_grad_norm =1.0

adv = GAE(
    gamma=gamma,
    lmbda=lmbda,
    value_network=bot_brain.get_value_operator(),
    average_gae=True,
    device=device
    # value_key="state_value"
)

loss_module = ClipPPOLoss( # Need to do the multi-head thing here
    actor=bot_brain.get_policy_operator(),
    critic=bot_brain.get_value_operator(),
    critic_coef=0.5,
    entropy_bonus=0.01,
    clip_epsilon=0.2,
)

# TODO CREATE COLLECTOR
env = HexEnv(bot_brain=bot_brain)

collector = SyncDataCollector( # I think this should be changed to a MultiSyncDataCollector or MutiaSyncDataCollector later to get multiprocessing for it.
    env,
    policy,
    frames_per_batch=frames_per_batch,
    total_frames=total_frames,
)

rb = TensorDictReplayBuffer(
    storage=LazyMemmapStorage(total_frames)  # Enough for a few batches
)

# TODO CREATE TRAINING LOOP

optimizer = torch.optim.Adam(bot_brain.parameters(), lr=3e-4)

# This loop might be wrong, I have one from the torchrl example below it.
for i, batch in enumerate(collector):
    # batch contains obs, action, reward, next_obs, done
    print(i)
    # Compute value estimates for advantage
    with torch.no_grad():
        batch = bot_brain(batch)
        # next state : done and terminated are true for everything
        batch = adv(batch) # For some reason, advantage breaks. I can't step in while debugging, which makes it quite hard to fix.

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

# for i, tensordict_data in enumerate(collector):
#     # we now have a batch of data to work with. Let's learn something from it.
#     for _ in range(num_epochs):
#         # We'll need an "advantage" signal to make PPO work.
#         # We re-compute it at each epoch as its value depends on the value
#         # network which is updated in the inner loop.
#         adv(tensordict_data)
#         data_view = tensordict_data.reshape(-1)
#         rb.extend(data_view.cpu())
#         for _ in range(frames_per_batch // sub_batch_size):
#             subdata = rb.sample(sub_batch_size)
#             loss_vals = loss_module(subdata.to(device))
#             loss_value = (
#                 loss_vals["loss_objective"]
#                 + loss_vals["loss_critic"]
#                 + loss_vals["loss_entropy"]
#             )

#             # Optimization: backward, grad clipping and optimization step
#             loss_value.backward()
#             # this is not strictly mandatory but it's good practice to keep
#             # your gradient norm bounded
#             torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
#             optimizer.step()
#             optimizer.zero_grad()
#             print(f"Loss: {loss_value.item()}")


