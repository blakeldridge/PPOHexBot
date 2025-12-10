from numpy import average, polyint
import torch
import torch.nn as nn
from torchrl.envs import EnvBase
from torchrl.envs.utils import check_env_specs
from tensordict import TensorDict
from torch.distributions import Categorical
from torchrl.objectives.ppo import ClipPPOLoss
from torchrl.objectives.value import GAE
from torchrl.collectors import SyncDataCollector
from torchrl.data import TensorDictReplayBuffer, LazyMemmapStorage, Unbounded, Bounded, Composite
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.envs import set_exploration_type, ExplorationType
import tensordict
from collections import defaultdict
from tqdm import tqdm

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
print(f"Using device: {device}")

class HexEnv(EnvBase):
    def __init__(self, bot_brain):
        super().__init__()
        # 0 = empty, 1 = agent, -1 = opponent
        
        # Action is index 0–8 (cell to place mark)
        self.num_actions = 121

        self.action_spec = Bounded(low=0,high=self.num_actions,shape=(1,), dtype=torch.long) # This should maybe be an int, if it's just giving indices
        self.observation_spec = Composite(
            observation = Bounded(low=-1,high=1,shape=(1,11,11), dtype=torch.float32), # Shape of 1,11,11, because we'll be passing boards with only 1 channel (for the CNN)
            mask = Unbounded(shape=(self.num_actions,),dtype=torch.bool))        
        self.reward_spec = Unbounded(shape=(1,))
        self.done_spec = Bounded(low=0, high=1, shape=(1,), dtype=torch.bool)

        self.board = None
        self.opp_move = None
        self.bot_brain = bot_brain
        # self.current_player = 1  # agent is always 1
        # I think we need to flip a coin for whether our bot goes first or second. 
        self.is_p1 = True #random.choice([True, False])
        # check_env_specs(self) # TODO: Comment this out when actually running training. Currently there's a flaky bug in here where our agent makes invalid moves, because it's just a random rollout for this, so it doesn't affect actual running.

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
            
        normal_board = self.learning_agent.normal_board
        self.all_indices = torch.tensor(range(self.num_actions))
        self.move_list = normal_board.cell_id_to_coordinates(self.all_indices)
    
    def _reset(self, td):
        print("reset called")
        #If I have to reset, then the main thing is resetting the board state
        # No clue what td would be passed into here.
        self.__handle_game_initialisation()
        our_player, _ = self.__get_player()
        normal_board = our_player.normal_board
        moves_validity = normal_board.is_valid_move_core(self.move_list)
        return TensorDict({
            "observation": normal_board.board.clone() ,
            "mask" : moves_validity.clone() 
        }, []).to(device)
    
    def __get_player(self):
        our_player = self.game.player1 if self.is_p1 else self.game.player2 
        opp_player = self.game.player2 if self.is_p1 else self.game.player1
        return our_player, opp_player

    def _step(self, td):
        action = td["action"]
        if action is None:
            raise RuntimeError("Policy returned no 'action' in step() call.")
         # This is how the game class handles things. It just increases the turn before moves are taken.
        # It also increases each player's move number, so they'll count each move that they make, which seems weird with swaps, but it's never used, at least in our implementation.
        our_player, opp_player = self.__get_player()
        # our_player.turn += 1

        self.game._turn += 1
        normal_board = our_player.normal_board
        interaction_type = tensordict.nn.probabilistic.interaction_type()
        
        # if interaction_type == InteractionType.DETERMINISTIC:
        #     move = normal_board.get_best_valid_move(action)
        # else: # This is a load of things to mask out invalid move
        #     all_indices = torch.tensor(range(len(action)))
        #     move_list = normal_board.cell_id_to_coordinates(all_indices)
        #     moves_validity = normal_board.is_valid_move_core(move_list)
        #     mask = moves_validity == False
        #     normalised_action = action.clone()
        #     normalised_action[mask] = -torch.inf
        #     sampler = Categorical(logits=normalised_action)
        #     chosen_index = sampler.sample()
        #     chosen_index = chosen_index.reshape(1,1)
        #     coordinates = normal_board.cell_id_to_coordinates(chosen_index)
        #     coordinates = torch.squeeze(coordinates)
        #     move = Move(coordinates[0], coordinates[1])
        chosen_index = action
        # print(chosen_index.item())
        # print(td['mask'][chosen_index.item()])
        # print(td['mask'])
        # TODO: Find out if there's a flaky bug here where it just picks an invalid move, even though the mask says that it's False, so shouldn't pick it.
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
        
        moves_validity = normal_board.is_valid_move_core(self.move_list)
        
        won = self.game.board.has_ended(our_player.colour)
        if won:
            print("We won")
            return TensorDict({
                    "observation": our_player.normal_board.board.clone() ,
                    "mask": moves_validity.clone() ,
                    "reward": torch.tensor([1.0]),
                    "done": torch.tensor([True]),
                }, []).to(device)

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
        
        moves_validity = normal_board.is_valid_move_core(self.move_list)
        lost = self.game.board.has_ended(opp_player.colour)
        if lost:
            print("opponent won")
            return TensorDict({
                "observation": our_player.normal_board.board.clone() ,
                "mask": moves_validity.clone() ,
                "reward": torch.tensor([-1.0]) ,
                "done": torch.tensor([True]) ,
            }, []).to(device)

        
        else: #Carry on game, we can't draw in Hex
            # dummy_validity = torch.tensor([False]*self.num_actions,dtype=torch.bool)
            # dummy_validity[50:121] = True
            # dummy_validity = dummy_validity & moves_validity
            return TensorDict({
                "observation": our_player.normal_board.board.clone() ,
                "mask": moves_validity.clone() ,
                "reward": torch.tensor([0.0]) ,
                "done": torch.tensor([False]) ,
            }, []).to(device)

# wrap bot into callable policy
bot_brain = CNNBot(4).get_model() 
bot_brain.to(device)
val_net = bot_brain.get_value_operator()
policy = bot_brain.get_policy_operator()
print("policy device:", next(policy.parameters()).device)
print("value net device:", next(val_net.parameters()).device)


# TODO PPO LOSS AND ADVANTAGE

gamma = 0.99
lmbda = 0.95
frames_per_batch = 200
total_frames = 2000
num_epochs =2
sub_batch_size = 100
max_grad_norm =1.0
learning_rate = 1e-10

adv = GAE(
    gamma=gamma,
    lmbda=lmbda,
    value_network=val_net,
    average_gae=True,
    device=device
    # value_key="state_value"
)

loss_module = ClipPPOLoss( # Need to do the multi-head thing here
    actor=policy,
    critic=val_net,
    critic_coef=0.5,
    entropy_bonus=0.01,
    clip_epsilon=0.2,
    device=device
)

# TODO CREATE COLLECTOR
env = HexEnv(bot_brain=bot_brain)
env.to(device)

# for name, module in bot_brain.named_modules():
#     p = next(module.parameters(), None)
#     device_name = p.device if p != None else "None"
#     print(name, device_name)
# print("Val network time")
# for name, module in val_net.named_modules():
#     p = next(module.parameters(), None)
#     device_name = p.device if p != None else "None"
#     print(name, device_name)
# print("policy network time")
# for name, module in policy.named_modules():
#     p = next(module.parameters(), None)
#     device_name = p.device if p != None else "None"
#     print(name, device_name)

# def policy_fn(td):
#     print("policy device again:", next(policy.parameters()).device)
#     td = policy(td) 
    
#     return td

collector = SyncDataCollector( # I think this should be changed to a MultiSyncDataCollector or MutiaSyncDataCollector later to get multiprocessing for it.
    env,
    policy=policy,
    frames_per_batch=frames_per_batch,
    total_frames=total_frames,
    device=device,
    storing_device=device,
    policy_device=device,
    env_device=device
)

rb = TensorDictReplayBuffer(
    storage=LazyMemmapStorage(frames_per_batch),  # Enough for a few batches
    sampler=SamplerWithoutReplacement
)

# create training loop

optimizer = torch.optim.Adam(bot_brain.parameters(), lr=learning_rate)


# This loop might be wrong, I have one from the torchrl example below it.
# for i, batch in enumerate(collector):
#     # batch contains obs, action, reward, next_obs, done
#     print(i)
#     print(batch.shape)
#     print(batch.batch_size)
#     # Compute value estimates for advantage
#     with torch.no_grad():
#         # batch = bot_brain(batch)
#         # next state : done and terminated are true for everything
#         batch = adv(batch) # For some reason, advantage breaks. I can't step in while debugging, which makes it quite hard to fix.

#     # Store in replay buffer
#     rb.add(batch)

#     # PPO typically does multiple epochs over same batch
#     for j in range(frames_per_batch // sub_batch_size):       # PPO epochs
#         sub_batch = rb.sample(sub_batch_size)   # minibatch size
#         print(sub_batch.shape)
#         print(sub_batch.batch_size)
#         # Compute PPO loss
#         loss_td = loss_module(sub_batch)
#         # RuntimeError('accessing `data` under vmap transform is not allowed')
#         loss = (
#             loss_td["loss_objective"]
#             + loss_td["loss_critic"]
#             + loss_td["loss_entropy"]
#         )
#         print
#         print(f" sub batch {j+1}: all the losses : \n{loss_td["loss_objective"]=}\n{loss_td["loss_critic"]=}\n{loss_td["loss_entropy"]=}\nOverall Loss: {loss}")
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#     print("Loss:", loss.item())

logs = defaultdict(list)
pbar = tqdm(total=total_frames)
eval_str = ""

for i, tensordict_data in enumerate(collector):
    print("Inside the iteration at least somewhat")
    # we now have a batch of data to work with. Let's learn something from it.
    for _ in range(num_epochs):
        # We'll need an "advantage" signal to make PPO work.
        # We re-compute it at each epoch as its value depends on the value
        # network which is updated in the inner loop.
        tensordict_data = tensordict_data.to(device)
        adv(tensordict_data)
        data_view = tensordict_data.reshape(-1)
        # rb.extend(data_view.cpu())
        rb.extend(data_view)
        for k in range(frames_per_batch // sub_batch_size):
            subdata = rb.sample(sub_batch_size)
            subdata = subdata.to(device)
            print(subdata.shape)
            # loss_vals = loss_module(subdata.to(device))
            loss_vals = loss_module(subdata)
            loss_value = (
                loss_vals["loss_objective"]
                + loss_vals["loss_critic"]
                + loss_vals["loss_entropy"]
            )
            # 
            print(f"sub batch {k+1}: all the losses : \n{loss_vals["loss_objective"]=}\n{loss_vals["loss_critic"]=}\n{loss_vals["loss_entropy"]=}\nOverall Loss: {loss_value}")
            # Optimization: backward, grad clipping and optimization step
            #TESTING: Seeing if I still get nan's if I literally don't do any gradient update.
            loss_value.backward()
            # this is not strictly mandatory but it's good practice to keep
            # your gradient norm bounded
            torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            print(f"Loss: {loss_value.item()}")

    logs["reward"].append(tensordict_data["next", "reward"].mean().item())
    pbar.update(tensordict_data.numel())
    cum_reward_str = (
        f"average reward={logs['reward'][-1]: 4.4f} (init={logs['reward'][0]: 4.4f})"
    )
    logs["lr"].append(optimizer.param_groups[0]["lr"])
    lr_str = f"lr policy: {logs['lr'][-1]: 4.4f}"
    if i % 10 == 0:
        # We evaluate the policy once every 10 batches of data.
        # Evaluation is rather simple: execute the policy without exploration
        # (take the expected value of the action distribution) for a given
        # number of steps (1000, which is our ``env`` horizon).
        # The ``rollout`` method of the ``env`` can take a policy as argument:
        # it will then execute this policy at each step.
        with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
            # execute a rollout with the trained policy
            eval_rollout = env.rollout(1000, policy)
            logs["eval reward"].append(eval_rollout["next", "reward"].mean().item())
            logs["eval reward (sum)"].append(
                eval_rollout["next", "reward"].sum().item()
            )
            eval_str = (
                f"eval cumulative reward: {logs['eval reward (sum)'][-1]: 4.4f} "
                f"(init: {logs['eval reward (sum)'][0]: 4.4f}), "
            )
            del eval_rollout
    pbar.set_description(", ".join([eval_str, cum_reward_str, lr_str]))

    # We're also using a learning rate scheduler. Like the gradient clipping,
    # this is a nice-to-have but nothing necessary for PPO to work.

