# MCTSAgent.py
import copy
import math
import random
from time import perf_counter_ns

from src.AgentBase import AgentBase
from src.Board import Board
from src.Move import Move
from src.Colour import Colour

from tensordict import TensorDict
import torch

from src.Hexbot import CNNBot
from src.NormalisedBoard import NormalisedBoard


def opposite_colour(c: Colour) -> Colour:
    return Colour.BLUE if c == Colour.RED else Colour.RED


class MCTSNode:
    def __init__(
        self,
        board: Board,
        to_move: Colour,
        mcts_colour: Colour,
        bot_brain: CNNBot,
        parent=None,
        move: Move | None = None,
    ):
        self.board = board
        self.to_move = to_move
        self.mcts_colour = mcts_colour
        self.parent = parent
        self.move = move

        self.children: list[MCTSNode] = []
        self.untried_moves: list[Move] = []

        self.visits = 0
        self.wins = 0.0
        self.name = "MCTS CNN"

        self.bot_brain = bot_brain
        self.normal_board = NormalisedBoard(self.mcts_colour)
        self.normal_board.update_board_from_board(self.board)

        self.num_actions = 121
        self.all_indices = torch.tensor(range(self.num_actions))
        self.move_list = self.normal_board.cell_id_to_coordinates(self.all_indices)

        self.prior_probs: dict[int, float] = {}

    def _legal_moves(self) -> list[Move]:
        moves = []
        for x in range(self.board.size):
            for y in range(self.board.size):
                if self.board.tiles[x][y].colour is None:
                    moves.append(Move(x, y))
        return moves

    def fully_expanded(self) -> bool:
        return len(self.untried_moves) == 0 and len(self.children) > 0

    def is_terminal(self) -> bool:
        return self.board.has_ended(opposite_colour(self.to_move))

    def expand(self):
        # Compute CNN priors if first expansion
        if not self.untried_moves:
            board_tensor = self.normal_board.board
            moves_validity = self.normal_board.is_valid_move_core(self.move_list)
            td = TensorDict({"observation": board_tensor, "mask": moves_validity.clone()})

            model = self.bot_brain.get_model()
            model.eval()
            with torch.no_grad():
                hidden = self.bot_brain.common(td)["hidden"]
                logits = self.bot_brain.policy_module(hidden)
                logits[~moves_validity] = float('-inf')
                probs = torch.softmax(logits, dim=-1)

            legal_indices = torch.nonzero(moves_validity, as_tuple=True)[0]
            self.prior_probs = {idx.item(): probs[idx].item() for idx in legal_indices}

            # --- Dirichlet noise for root & shallow nodes ---
            epsilon = 0.25
            alpha = 0.3

            legal_indices = list(self.prior_probs.keys())
            noise = torch.distributions.Dirichlet(
                torch.full((len(legal_indices),), alpha)
            ).sample().tolist()

            for i, idx in enumerate(legal_indices):
                self.prior_probs[idx] = (
                    (1 - epsilon) * self.prior_probs[idx]
                    + epsilon * noise[i]
                )

            sorted_indices = sorted(self.prior_probs, key=lambda idx: self.prior_probs[idx], reverse=True)
            self.untried_moves = [
                Move(*self.normal_board.cell_id_to_coordinates(torch.tensor([idx]))[0].tolist())
                for idx in sorted_indices
            ]

        if self.parent is not None and self.parent.parent is not None:
            # depth >= 2 → random expansion
            legal = self._legal_moves()
            move = random.choice(legal)
        else:
            move = self.untried_moves.pop(0)
        new_board = copy.deepcopy(self.board)
        new_board.set_tile_colour(move.x, move.y, self.to_move)

        child = MCTSNode(
            new_board,
            opposite_colour(self.to_move),
            self.mcts_colour,
            self.bot_brain,
            parent=self,
            move=move,
        )
        self.children.append(child)
        return child

    def best_child(self, c_p=1.4):
        total_visits = sum(c.visits for c in self.children)

        def puct(child: MCTSNode):
            idx = self.normal_board_move_index(child.move)
            prior = self.prior_probs.get(idx, 1e-5)
            q = (child.wins / child.visits) if child.visits > 0 else 0.0
            u = c_p * math.sqrt(total_visits) * (prior ** 0.5) / (1 + child.visits)
            return q + u

        return max(self.children, key=puct)

    def normal_board_move_index(self, move: Move):
        for idx in range(self.num_actions):
            c = self.normal_board.cell_id_to_coordinates(torch.tensor([idx]))
            if c[0, 0].item() == move.x and c[0, 1].item() == move.y:
                return idx
        return -1

    def rollout(self, device="cpu", max_depth=16, top_k=5):
        board = copy.deepcopy(self.board)
        rollout_normal = NormalisedBoard(self.mcts_colour)
        rollout_normal.update_board_from_board(board)
        player = self.to_move

        model = self.bot_brain.get_model()
        model.eval()

        # --- CNN value at leaf ---
        board_tensor = rollout_normal.board
        mask = rollout_normal.is_valid_move_core(self.move_list)
        td = TensorDict({"observation": board_tensor, "mask": mask}).to(device)

        with torch.no_grad():
            cnn_value = model.get_value_operator()(td)["state_value"].item()

        # --- Short rollout ---
        for _ in range(max_depth):
            if board.has_ended(opposite_colour(player)):
                break

            board_tensor = rollout_normal.board
            mask = rollout_normal.is_valid_move_core(self.move_list)
            td = TensorDict(
                {"observation": board_tensor, "mask": mask.clone()},
                batch_size=[]
            ).to(device)

            with torch.no_grad():
                hidden = self.bot_brain.common(td)["hidden"]
                logits = self.bot_brain.policy_module(hidden)
                logits[~mask] = float("-inf")
                probs = torch.softmax(logits, dim=-1)

                if random.random() < 0.7:
                    # random legal move
                    legal_indices = torch.nonzero(mask, as_tuple=True)[0]
                    idx = random.choice(legal_indices.tolist())
                else:
                    # CNN-biased
                    topk = torch.topk(probs, min(top_k, mask.sum().item()))
                    idx = random.choices(
                        topk.indices.tolist(),
                        weights=topk.values.tolist(),
                        k=1
                    )[0]

            coords = rollout_normal.cell_id_to_coordinates(torch.tensor([idx]))[0]
            move = Move(coords[0].item(), coords[1].item())

            board.set_tile_colour(move.x, move.y, player)
            rollout_normal.update_board_state(move, player)
            player = opposite_colour(player)

        # --- rollout result ---
        if board.has_ended(self.mcts_colour):
            rollout_value = 1.0
        elif board.has_ended(opposite_colour(self.mcts_colour)):
            rollout_value = -1.0
        else:
            return cnn_value

        # --- blended value ---
        alpha = 0.1
        return alpha * cnn_value + (1 - alpha) * rollout_value

    def backpropagate(self, value: float):
        self.visits += 1
        self.wins += value
        if self.parent:
            self.parent.backpropagate(value)

class MCTSCnnAgent(AgentBase):
    """MCTS agent guided by PPO CNN policy + value"""
    def __init__(
        self,
        colour: Colour,
        time_limit_ns: int = 100_000_000,
        max_rollouts: int = 1000,
        exploration: float = 0.4,
    ):
        super().__init__(colour)
        self.time_limit_ns = time_limit_ns
        self.max_rollouts = max_rollouts
        self.exploration = exploration
        self.bot_brain = CNNBot(16, "agents/MCTSCnnAgent/checkpoint.pth")

    def candidate_moves(self, board: Board) -> list[Move]:
        size = board.size
        candidates = set()

        for x in range(size):
            for y in range(size):
                if board.tiles[x][y].colour is not None:
                    for dx, dy in [(-1,0),(1,0),(0,-1),(0,1),(-1,1),(1,-1)]:
                        nx, ny = x + dx, y + dy
                        if 0 <= nx < size and 0 <= ny < size:
                            if board.tiles[nx][ny].colour is None:
                                candidates.add((nx, ny))

        return [Move(x, y) for x, y in candidates]
    
    def immediate_tactics(self, board, colour):
        opponent = opposite_colour(colour)
        legal = self.candidate_moves(board)

        # Win in 1
        for m in legal:
            if self.is_win_after_move(board, m, colour):
                return m

        # Block opponent win in 1
        for m in legal:
            b = copy.deepcopy(board)
            b.set_tile_colour(m.x, m.y, opponent)
            if b.has_ended(opponent):
                return m

        return None

    def is_win_after_move(self, board: Board, move: Move, colour: Colour) -> bool:
        b = copy.deepcopy(board)
        b.set_tile_colour(move.x, move.y, colour)
        return b.has_ended(colour)

    def fast_win_in_two(self, board: Board, colour: Colour, max_opponent=3) -> Move | None:
        opponent = opposite_colour(colour)
        m1_candidates = self.candidate_moves(board)

        for m1 in m1_candidates:
            b1 = copy.deepcopy(board)
            b1.set_tile_colour(m1.x, m1.y, colour)

            if b1.has_ended(colour):
                return m1

            opponent_moves = self.candidate_moves(b1)
            random.shuffle(opponent_moves)
            opponent_moves = opponent_moves[:max_opponent]

            forced = True
            for r in opponent_moves:
                b2 = copy.deepcopy(b1)
                b2.set_tile_colour(r.x, r.y, opponent)

                can_win = False
                for m2 in self.candidate_moves(b2):
                    if self.is_win_after_move(b2, m2, colour):
                        can_win = True
                        break

                if not can_win:
                    forced = False
                    break

            if forced:
                return m1

        return None

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        if turn >= 18:
            move = self.immediate_tactics(board, self.colour)
            if move:
                print("immediate action in play")
                return move

        elif turn >= 30:
            move = self.fast_win_in_two(board, self.colour)
            if move:
                print("Forced win in play")
                return move

        start = perf_counter_ns()
        root = MCTSNode(
            copy.deepcopy(board),
            self.colour,
            self.colour,
            self.bot_brain
        )

        rollouts = 0
        while perf_counter_ns() - start < self.time_limit_ns and rollouts < self.max_rollouts:
            node = root
            # --- Selection ---
            while not node.is_terminal() and node.fully_expanded():
                node = node.best_child(self.exploration)

            # --- Expansion ---
            if not node.is_terminal() and not node.fully_expanded():
                node = node.expand()

            # --- Leaf evaluation ---
            value = node.rollout()

            # --- Backpropagation ---
            node.backpropagate(value)
            rollouts += 1

        # Pick most visited child
        best_child = max(root.children, key=lambda c: c.visits)
        return best_child.move