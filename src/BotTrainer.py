import argparse
import os
import random
import time
from collections import defaultdict

import torch
import torch.nn as nn
from torch import multiprocessing as mp
from tqdm import tqdm

from tensordict import TensorDict

from torchrl.collectors import SyncDataCollector
from torchrl.data import (
    Bounded,
    Composite,
    LazyMemmapStorage,
    TensorDictReplayBuffer,
    Unbounded,
)
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.envs import (
    EnvBase,
    ExplorationType,
    set_exploration_type,
)
from torchrl.objectives.ppo import ClipPPOLoss
from torchrl.objectives.value import GAE

# from agents.MCTSAgent.MCTSAgent import MCTSAgent
from agents.MinimaxAgent.MinimaxAgent import MinimaxAgent
from agents.HXMinimaxAgent.HXMinimaxAgent import HXMinimaxAgent
from agents.MinimaxBeamAgent.MinimaxBeamAgent import MinimaxBeamAgent

from src.Colour import Colour
from src.CNNAgent import CNNAgent
from src.Game import Game
from src.Hexbot import CNNBot
from src.Move import Move
from src.Player import Player
from src.agent.azalea_agent.azalea_agent import AzaleaAgent

mp.set_start_method("spawn", force=True)


# Opponent Imports

NUM_LAYERS = 16


class HexEnv(EnvBase):
    """
        A TorchRL-compatible environment wrapper for the Hex board game.

        This environment exposes the Hex game as a reinforcement learning
        environment, used to train any custom agent against other Hex opponents.

        The environment handles:
        - Automatic random assignment of agent colour / turn order.
        - Move legality checking.
        - Board state updating for both players.
        - Reward assignment (+1 win, -1 loss, 0 otherwise).
        - Action masking to restrict the policy to legal moves.
    """

    def __init__(self, bot_brain: nn.Module, opponent_brain: nn.Module = None):
        """
            Initialize the Hex environment, action/observation specs, and default
            game state.

            :param bot_brain : torch.nn.Module
                Neural network module used to construct the CNNAgent for the RL
                player. The bot is wrapped to produce both policy and value heads.
        """

        super().__init__()
        self.num_actions = 121

        self.action_spec = Bounded(low=0, high=self.num_actions, shape=(
            1,), dtype=torch.long)  # This should maybe be an int, if it's just giving indices
        self.observation_spec = Composite(
            # Shape of 1,11,11, because we'll be passing boards with only 1 channel (for the CNN)
            observation=Bounded(
                low=-1, high=1, shape=(1, 11, 11), dtype=torch.float32),
            mask=Unbounded(shape=(self.num_actions,), dtype=torch.bool))
        self.reward_spec = Bounded(
            shape=(1,), low=-1, high=1, dtype=torch.float32)
        self.done_spec = Bounded(low=0, high=1, shape=(1,), dtype=torch.bool)

        self.board = None
        self.opp_move = None
        self.bot_brain = bot_brain
        # Randomly decide whether to play as player 1 or player 2
        self.is_p1 = random.choice([True, False])

        self.opponents = ["16-layer", "4-layer", "minimax-beam", "minimax-hard"]
        if NUM_LAYERS == 16:
            self.opponent_probs = [0.4, 0, 0.3, 0.3]
        else:
            self.opponent_probs = [0, 0.4, 0.3, 0.3]

        # internal flag not strictly required, but keep track if a terminal
        # return has just been produced. We also proactively reinitialise
        # the game after producing a terminal return to avoid the collector
        # calling _step() on a finished game.
        self._just_ended = False
        # check_env_specs(self) # TODO: Comment this out when actually running training. Currently there's a flaky bug in here where our agent makes invalid moves, because it's just a random rollout for this, so it doesn't affect actual running.
        self.__handle_game_initialisation()

    def _set_seed(self, seed):
        # Empty function required for EnvBase
        pass

    def __handle_game_initialisation(self):
        """
            Internal helper to construct a new Hex game instance.

            Randomly assigns the agent to play as either Player 1
            (red) or Player 2 (blue). If the agent plays second, the opponent
            immediately performs the opening move.

            This function initializes:
            - The Game instance.
            - The learning agent reference.
            - The initial board and valid-move mask.
            - The opponent move (if applicable).

            :raises ValueError:
                If the opponent agent generates an invalid move.
        """
        # Set up previous checkpoint for opponent bot brain (when self-playing)
        self.is_p1 = random.choice([True, False])
        opponent = random.choices(
            self.opponents, weights=self.opponent_probs, k=1)[0]
        opp_colour = Colour.BLUE if self.is_p1 else Colour.RED
        our_colour = Colour.opposite(opp_colour)

        if opponent == '16-layer':
            if len(checkpoint_paths_16) <= 1:
                opp_brain = self.bot_brain
            else:
                opp_model_path = random.choice(checkpoint_paths_16[-10:-1])
                opp_brain = CNNBot(16, opp_model_path).get_model()

            # print(f"Playing against : {opp_model_path}")
            opp_brain.to(device)
            opp_player = CNNAgent(opp_colour, opp_brain, device)
        elif opponent == "4-layer":
            if len(checkpoint_paths_4) <= 1:
                opp_brain = self.bot_brain
            else:
                opp_model_path = random.choice(checkpoint_paths_4[-10:-1])
                opp_brain = CNNBot(4, opp_model_path).get_model()

            # print(f"Playing against : {opp_model_path}")
            opp_brain.to(device)
            opp_player = CNNAgent(opp_colour, opp_brain, device)
        elif opponent == 'azalea':
            opp_player = AzaleaAgent(colour=opp_colour)
        elif opponent == 'minimax-hard':
            opp_player = HXMinimaxAgent(colour=opp_colour)
        elif opponent == 'minimax-beam':
            opp_player = MinimaxBeamAgent(colour=opp_colour)

        # Check whether we are player 1 or 2 for this game
        if not self.is_p1:
            self.game = Game(player1=Player(name="player_1", agent=opp_player), player2=Player(
                name="player_2", agent=CNNAgent(our_colour, self.bot_brain, device)))
            # self.game = Game(player1=Player(name="player_1", agent=SwapperAgent(Colour.RED)), player2=Player(name="player_2", agent=CNNAgent(Colour.BLUE, self.bot_brain, device)))

            # Play Opponent move first (before _step)
            self.learning_agent = self.game.player2.agent

            our_player, opp_player = self.__get_agents()
            normal_board = our_player.normal_board

            self.game._turn += 1

            # Opponent move
            opp_move = opp_player.make_move(
                self.game.turn, self.game.board, None)
            self.opp_move = opp_move

            # Keep internal board state updated
            normal_board.update_board_state(opp_move, opp_player.colour)

            if self.game.is_valid_move(opp_move, self.game.turn, self.game.board):
                self.game._make_move(opp_move)
                # Ensure game variables are updated
                self.game.current_player = Colour.opposite(
                    self.game.current_player)
            else:
                raise ValueError("Opponent agent generated an invalid move.")

            # increment after to stop swap move issue
            self.game._turn += 1
        else:
            self.game = Game(player1=Player(name="player_1", agent=CNNAgent(
                our_colour, self.bot_brain, device)), player2=Player(name="player_2", agent=opp_player))
            # self.game = Game(player1=Player(name="player_1", agent=CNNAgent(Colour.RED,self.bot_brain, device)), player2=Player(name="player_2", agent=SwapperAgent(Colour.BLUE)))
            self.learning_agent = self.game.player1.agent

        normal_board = self.learning_agent.normal_board
        self.all_indices = torch.tensor(range(self.num_actions))
        self.move_list = normal_board.cell_id_to_coordinates(self.all_indices)

    def _reset(self, td: TensorDict):
        """
            Reset the environment to a new game.

            Randomizes which player the learning agent will be, reinitializes
            the Hex game, and returns the initial observation along with a mask
            indicating move legality.

            :param td : TensorDict
                Unused input TensorDict required by TorchRL reset signature.

            :returns tensordict.TensorDict:
                A TensorDict containing:
                - observation: float32 tensor of shape (1, 11, 11)
                - mask: boolean tensor of shape (121,)
        """
        # print("reset called")
        # Reset board state
        # self.__handle_game_initialisation() # We're gonna try sticking this inside the step function stuff now. It's stupid, but we'll see.

        # Reset game information
        our_player, _ = self.__get_agents()
        normal_board = our_player.normal_board
        moves_validity = normal_board.is_valid_move_core(self.move_list)

        return TensorDict({
            "observation": normal_board.board.clone(),
            "mask": moves_validity.clone(),
            "done": torch.tensor([False]),
            "terminated": torch.tensor([False])
        }, []).to(device)

    def __get_agents(self) -> tuple:
        """
        Return references to the agent and opponent.

        :returns tuple(AgentBase, AgentBase):
            (our_player, opp_player) in that order.
        """

        our_player = self.game.player1 if self.is_p1 else self.game.player2
        opp_player = self.game.player2 if self.is_p1 else self.game.player1
        return our_player.agent, opp_player.agent

    def _step(self, td: TensorDict):
        """
            Execute one environment step given an agent action.

            Performs the following:
            - Applies the learning agent's move.
            - Updates internal board state.
            - Checks for win/loss after the agent move.
            - Applies the opponent's move (if the game has not ended).
            - Produces reward and done flags accordingly.
            - Regenerates action masks for valid moves.

            :param td : TensorDict
                A TensorDict containing the key:
                - "action": Long tensor specifying the selected move index.
            :returns tensordict.TensorDict:
                Contains:
                - observation : updated board state (float32)
                - mask : boolean array for valid moves
                - reward : tensor([1]), tensor([-1]), or tensor([0])
                - done : tensor([True]) or tensor([False])
            :raises RuntimeError:
                If no "action" is provided.
            :raises ValueError:
                If either agent attempts an invalid move.
        """
        global wins, losses
        # Extract move taken by our policy
        if torch.equal(td['done'], torch.tensor([True]).to(device)):
            print("Done is true for some reason")

        action = td["action"]
        if action is None:
            raise RuntimeError("Policy returned no 'action' in step() call.")

        our_player, opp_player = self.__get_agents()

        # Game starts from turn 1, so increment turn before each move
        self.game._turn += 1
        normal_board = our_player.normal_board

        chosen_index = action

        # # TODO: Find out if there's a flaky bug here where it just picks an invalid move, even though the mask says that it's False, so shouldn't pick it.
        # # Agent move
        chosen_index = chosen_index.reshape(1, 1)
        coordinates = normal_board.cell_id_to_coordinates(chosen_index)
        coordinates = torch.squeeze(coordinates)
        move = Move(coordinates[0].item(), coordinates[1].item())

        # move = our_player.make_move(self.game.turn, self.game.board, self.opp_move)

        # Keep internal board state updated
        # board = normal_board.board.clone().to(device)
        # if not torch.equal(td['observation'],board):
        #     print(td['observation'])
        #     print(board)
        #     print(self.game.board.print_board())
        #     print(td['observation'] == board)

        # if not normal_board.is_valid_move(move):
        #     print(td['observation'])
        #     print(board)
        #     print(td['observation'] == board)
        # DEBUGGING

        normal_board.update_board_state(move, our_player.colour)

        if self.game.is_valid_move(move, self.game._turn, self.game._board):
            self.game._make_move(move)
            # Ensure game variables are updated
            self.game.current_player = Colour.opposite(
                self.game.current_player)
        else:
            raise ValueError(
                "our agent's move was invalid according to the game")

        # Create mask for valid-only moves
        moves_validity = normal_board.is_valid_move_core(self.move_list)

        # Check win/draw
        won = self.game.board.has_ended(our_player.colour)
        if won:
            # print("Our bot won")
            # print(self.game.board.print_board())
            wins += 1
            ret = TensorDict({
                "observation": normal_board.board.clone(),
                "mask": moves_validity.clone(),
                "reward": torch.tensor([1.0]),
                "done": torch.tensor([True]),
                "terminated": torch.tensor([True])
            }, [])
            # Reinitialise internal game state so the env is ready if _step
            # is (incorrectly) called again before a reset by the collector.
            self.__handle_game_initialisation()

            return ret.to(device)

        # Opponent move
        self.game._turn += 1
        opp_move = opp_player.make_move(self.game.turn, self.game.board, move)
        self.opp_move = opp_move

        # Keep internal board state updated
        normal_board.update_board_state(opp_move, opp_player.colour)

        if self.game.is_valid_move(opp_move, self.game.turn, self.game.board):
            self.game._make_move(opp_move)
            # Ensure game variables are updated
            self.game.current_player = Colour.opposite(
                self.game.current_player)
        else:
            raise ValueError("Opponent agent generated an invalid move.")

        moves_validity = normal_board.is_valid_move_core(self.move_list)
        lost = self.game.board.has_ended(opp_player.colour)

        # Check for opponent win/draw
        if lost:
            # print("Opponent won")
            # print(self.game.board.print_board())
            losses += 1
            ret = TensorDict({
                "observation": normal_board.board.clone(),
                "mask": moves_validity.clone(),
                "reward": torch.tensor([-1.0]),
                "done": torch.tensor([True]),
                "terminated": torch.tensor([True])
            }, [])
            # See note above: proactively reinitialise to avoid stale state
            self.__handle_game_initialisation()
            return ret.to(device)

        # Continue game
        else:
            return TensorDict({
                "observation": normal_board.board.clone(),
                "mask": moves_validity.clone(),
                "reward": torch.tensor([0.0]),
                "done": torch.tensor([False]),
                "terminated": torch.tensor([False])
            }, []).to(device)


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Argument parser to get checkpoint paths
    parser = argparse.ArgumentParser(
        description="Train or evaluate the Hex AI model."
    )

    parser.add_argument(
        "--modelPath",
        type=str,
        required=False,
        help="Path to saved model"
    )

    args = parser.parse_args()

    # Wrap bot into callable policy
    bot_brain = CNNBot(NUM_LAYERS, args.modelPath).get_model()
    bot_brain.to(device)

    if args.modelPath:
        current_checkpoint = int(args.modelPath.split("_")[-1][:-4])
    else:
        current_checkpoint = 0

    val_net = bot_brain.get_value_operator()
    policy = bot_brain.get_policy_operator()

    weights_dir_4 = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../data/model-4"))
    os.makedirs(weights_dir_4, exist_ok=True)

    checkpoint_paths_4 = sorted(
        [os.path.join(weights_dir_4, f) for f in os.listdir(weights_dir_4)])

    weights_dir_16 = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../data/model-16"))
    os.makedirs(weights_dir_16, exist_ok=True)

    checkpoint_paths_16 = sorted(
        [os.path.join(weights_dir_16, f) for f in os.listdir(weights_dir_16)])

    wins = 0
    losses = 0

    # Sanity Check
    print("policy device:", next(policy.parameters()).device)
    print("value net device:", next(val_net.parameters()).device)

    # PPO Loss
    gamma = 0.99
    lmbda = 0.95
    frames_per_batch = 2000
    num_batches = 1000  # 10,000 seems excessive
    total_frames = frames_per_batch * num_batches
    num_epochs = 3
    sub_batch_size = 200
    max_grad_norm = 0.5
    learning_rate = 3e-4
    critic_coeff = 0.1
    entropy_bonus = 0.01
    clip_epsilon = 0.02

    adv = GAE(
        gamma=gamma,
        lmbda=lmbda,
        value_network=val_net,
        average_gae=True,
        device=device
    )

    # TODO Need to do the multi-head (For multi-processing)
    loss_module = ClipPPOLoss(
        actor=policy,
        critic=val_net,
        critic_coeff=critic_coeff,
        entropy_bonus=entropy_bonus,
        clip_epsilon=clip_epsilon,
        device=device
    )

    # Create hex environment
    env = HexEnv(bot_brain=bot_brain)
    env.to(device)
    def create_env(): return HexEnv(bot_brain=bot_brain)

    # TODO Change to MultiSyncDataCollector or MutiaSyncDataCollector for multiprocessing
    collector = SyncDataCollector(
        create_env_fn=env,
        policy=policy,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        device=device,
        storing_device=device,
        policy_device=device,
        env_device=device
        # update_at_each_batch=True
    )

    rb = TensorDictReplayBuffer(
        storage=LazyMemmapStorage(frames_per_batch),
        sampler=SamplerWithoutReplacement
    )

    optimizer = torch.optim.Adam(bot_brain.parameters(), lr=learning_rate)

    # Training Loop

    logs = defaultdict(list)
    pbar = tqdm(total=total_frames)
    eval_str = ""

    # Enable anomaly detection to find NaN-producing operations
    torch.autograd.set_detect_anomaly(True)

    checkpoint_time = time.time()

    for i, tensordict_data in enumerate(collector):
        for _ in range(num_epochs):
            # Compute advantage at each epoch
            tensordict_data = tensordict_data.to(device)
            adv(tensordict_data)
            advantages = tensordict_data.get("advantage")

            # This scales it to a normalised distrubtion, which might help
            # if advantages is not None and advantages.numel() > 1:
            #     advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            #     advantages = torch.clamp(advantages, -5.0, 5.0) # If it's 5 stds out, then it's just crazy.
            #     tensordict_data.set("advantage", advantages)

            data_view = tensordict_data.reshape(-1)
            rb.extend(data_view)

            for k in range(frames_per_batch // sub_batch_size):
                subdata = rb.sample(sub_batch_size)

                # if "action_log_prob" in subdata.keys():
                #     subdata.set("action_log_prob", subdata.get("action_log_prob").detach().clone().to(torch.float32))

                # # also detach any stored logits/probs
                # if "probs" in subdata.keys():
                #     subdata.set("probs", subdata.get("probs").detach().clone().to(torch.float32))

                loss_vals = loss_module(subdata.to(device))

                loss_value = (
                    loss_vals["loss_objective"]
                    + loss_vals["loss_critic"]
                    + loss_vals["loss_entropy"]
                )

                # print(f"sub batch {k+1}: all the losses : \n{loss_vals['loss_objective']=}\n{loss_vals['loss_critic']=}\n{loss_vals['loss_entropy']=}\nOverall Loss: {loss_value}")

                optimizer.zero_grad()
                loss_value.backward()

                torch.nn.utils.clip_grad_norm_(
                    bot_brain.parameters(), max_grad_norm)
                optimizer.step()

        logs["reward"].append(tensordict_data["next", "reward"].mean().item())
        pbar.update(tensordict_data.numel())
        cum_reward_str = (
            f"average reward={logs['reward'][-1]: 4.4f} (init={logs['reward'][0]: 4.4f})"
        )
        logs["lr"].append(optimizer.param_groups[0]["lr"])
        lr_str = f"lr policy: {logs['lr'][-1]: 4.4f}"
        if i % 10 == 9:
            # Save Module - Output Stats

            # Choose correct path to save weights (based on number of layers)
            if NUM_LAYERS == 16:
                weights_dir = weights_dir_16
            else:
                weights_dir = weights_dir_4

            current_checkpoint += 1
            print("\n\n\n\n--- SAVING MODULE ---\n")
            checkpoint_path = f"{weights_dir}/checkpoint_{(current_checkpoint):03d}.pth"
            torch.save(bot_brain.to("cpu").state_dict(), checkpoint_path)
            # Put it back on cuda after saving it in the more readable format.
            bot_brain.to(device)
            print(
                f"Batches {i + 1} / {num_batches} :\n --- Weights Saved in {checkpoint_path}")
            print("\nStats : ")
            print(f" --- Wins   : {wins}")
            print(f" --- Losses : {losses}")
            print(
                f"\nTime Taken : \n --- {(time.time() - checkpoint_time):.2f} secs")
            print("\n---------------------")

            wins = 0
            losses = 0
            checkpoint_time = time.time()
            checkpoint_paths = sorted(
                [os.path.join(weights_dir, f) for f in os.listdir(weights_dir)])
            # We evaluate the policy once every 10 batches of data.
            # Evaluation is rather simple: execute the policy without exploration
            # (take the expected value of the action distribution) for a given
            # number of steps (1000, which is our ``env`` horizon).
            # The ``rollout`` method of the ``env`` can take a policy as argument:
            # it will then execute this policy at each step.
            with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
                # execute a rollout with the trained policy
                eval_rollout = env.rollout(1000, policy)
                logs["eval reward"].append(
                    eval_rollout["next", "reward"].mean().item())
                logs["eval reward (sum)"].append(
                    eval_rollout["next", "reward"].sum().item()
                )
                eval_str = (
                    f"eval cumulative reward: {logs['eval reward (sum)'][-1]: 4.4f} "
                    f"(init: {logs['eval reward (sum)'][0]: 4.4f}), "
                )
                del eval_rollout
        pbar.set_description(", ".join([eval_str, cum_reward_str, lr_str]))

        # TODO: Consider having a scheduler here, for tuning down the learning rate as we go.
