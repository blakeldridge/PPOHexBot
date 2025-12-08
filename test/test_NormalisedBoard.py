import pytest
from src.Colour import Colour
from src.Move import Move
from src.NormalisedBoard import NormalisedBoard
import torch

"""
Run command: python -m test.test_NormalisedBoard
"""


@pytest.fixture(scope="module")
def normalised_board_player_1():
    # NOTE: The same NormalisedBoard instance will be used for all tests in this file
    # From Player 1's perspective
    # Initially, Player 1 is RED
    return NormalisedBoard(Colour.RED)


@pytest.fixture(scope="module")
def normalised_board_player_2():
    # NOTE: The same NormalisedBoard instance will be used for all tests in this file
    # From Player 2's perspective
    # Initially, Player 2 is BLUE
    return NormalisedBoard(Colour.BLUE)


@pytest.fixture
def normalised_board_player_temp():
    return NormalisedBoard(Colour.RED)

# ==========================================


# NOTE: Order matters here because we will be using the same instance of NormalisedBoard
# In the form of [(normalised_board_red, normalised_board_blue)]
expected_board_states = []
# set_board_state() returns a deep copy
# From player 1's perspective
# Initially, player 1 is RED
current_normalised_board_player_1 = NormalisedBoard(Colour.RED)
# From player 2's perspective
# Initially, player 2 is BLUE
current_normalised_board_player_2 = NormalisedBoard(Colour.BLUE)

# Make a move
current_normalised_board_player_1 = current_normalised_board_player_1.set_board_state(
    2, 0, 1)
current_normalised_board_player_2 = current_normalised_board_player_2.set_board_state(
    0, 2, -1)
expected_board_states.append(
    (current_normalised_board_player_1, current_normalised_board_player_2))

# # Make a move
# Swap move
current_normalised_board_player_1 = current_normalised_board_player_1.set_board_state(
    2, 0, 0)
current_normalised_board_player_1 = current_normalised_board_player_1.set_board_state(
    0, 2, -1)
current_normalised_board_player_2 = current_normalised_board_player_2.set_board_state(
    0, 2, 0)
current_normalised_board_player_2 = current_normalised_board_player_2.set_board_state(
    2, 0, 1)
expected_board_states.append(
    (current_normalised_board_player_1, current_normalised_board_player_2))

# Colours of players are switched

# Make a move
current_normalised_board_player_1 = current_normalised_board_player_1.set_board_state(
    7, 5, 1)
current_normalised_board_player_2 = current_normalised_board_player_2.set_board_state(
    5, 7, -1)
expected_board_states.append(
    (current_normalised_board_player_1, current_normalised_board_player_2))

# Make a move
current_normalised_board_player_1 = current_normalised_board_player_1.set_board_state(
    6, 4, -1)
current_normalised_board_player_2 = current_normalised_board_player_2.set_board_state(
    4, 6, 1)
expected_board_states.append(
    (current_normalised_board_player_1, current_normalised_board_player_2))

# Make a move
current_normalised_board_player_1 = current_normalised_board_player_1.set_board_state(
    2, 8, 1)
current_normalised_board_player_2 = current_normalised_board_player_2.set_board_state(
    8, 2, -1)
expected_board_states.append(
    (current_normalised_board_player_1, current_normalised_board_player_2))


test_update_board_state_results = [
    # In the form of (move_x, move_y, move_colour, new_player_1_colour, new_player_2_colour, new_turn_num, new_board_states)
    (2, 0, Colour.RED, Colour.RED, Colour.BLUE, 1, expected_board_states[0]),
    (-1, -1, Colour.BLUE, Colour.BLUE,
     Colour.RED, 2, expected_board_states[1]),
    # Colours of players are switched
    (5, 7, Colour.BLUE, Colour.BLUE, Colour.RED, 3, expected_board_states[2]),
    (4, 6, Colour.RED, Colour.BLUE, Colour.RED, 4, expected_board_states[3]),
    (8, 2, Colour.BLUE, Colour.BLUE, Colour.RED, 5, expected_board_states[4])
]

# ==========================================

test_cell_ids_to_coordinates_results = [
    # In the form of (cell_ids, row_num, column_num, expected_coordinates)
    (torch.tensor([0, 1, 2, 3, 4, 5, 6], dtype=torch.long), 11, 11, torch.tensor(
        [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0]], dtype=torch.long)),
    (torch.tensor([0, 2, 4, 6, 1, 3, 5], dtype=torch.long), 11, 11, torch.tensor(
        [[0, 0], [2, 0], [4, 0], [6, 0], [1, 0], [3, 0], [5, 0]], dtype=torch.long)),
    (torch.tensor([0, 1, 2, 3, 4, 5, 6], dtype=torch.long), 3, 3, torch.tensor(
        [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [0, 2]], dtype=torch.long)),
    (torch.tensor([0, 2, 4, 6, 1, 3, 5], dtype=torch.long), 3, 3, torch.tensor(
        [[0, 0], [2, 0], [1, 1], [0, 2], [1, 0], [0, 1], [2, 1]], dtype=torch.long))
]

# ==========================================

test_is_valid_move_core_results = [
    # In the form of ([[move_1_x, move_1_y], [move_2_x, move_2_y], ...], [bool_valid_move_1, bool_valid_move_2, ...])
    (torch.tensor([[-1, -1], [0, 0], [10, 10], [-10, 0], [0, 100]]),
     torch.tensor([True, True, True, False, False, False]))
]

# ==========================================
# TODO: Add unit test for is_valid_move()
test_is_valid_move_results = []

# ==========================================
test_get_best_valid_move_results = [
    # In the form of ([move_probability_1, move_probability_2, ...], [(move_made_1, move_colour_1), (move_made_2, move_colour_2)], best_valid_move)
    # best_valid_move is assumed to be a non-swap move
    # best_valid_move has the highest move_probability
    (torch.tensor([
        0, 0.415, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0,
        0.005, 0.005, 0, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0
    ], dtype=torch.float64), [
        (Move(3, 7), Colour.RED),
        (Move(0, 0), Colour.BLUE),
        (Move(2, 1), Colour.RED),
        (Move(10, 0), Colour.BLUE)
    ],
        Move(1, 0)),
    # best_valid_move is assumed to be a swap move
    # best_valid_move has the highest move_probability
    (torch.tensor([
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.4
    ], dtype=torch.float64), [
        (Move(3, 7), Colour.RED)
    ],
        Move(-1, -1)),
    # best_valid_move is assumed to be a non-swap move
    # best_valid_move has the second highest move_probability
    (torch.tensor([
        0.2, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.205
    ], dtype=torch.float64), [
        (Move(3, 7), Colour.RED),
        (Move(0, 1), Colour.BLUE)
    ],
        Move(0, 0)),
    # best_valid_move is assumed to be a non-swap move
    # best_valid_move has the second highest move_probability
    (torch.tensor([
        0.2, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.205, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
        0.005
    ], dtype=torch.float64), [
        (Move(3, 7), Colour.RED),
        (Move(0, 1), Colour.BLUE)
    ],
        Move(0, 0))
]

# ========================================================


@pytest.mark.parametrize("x, y, move_colour, expected_new_player_1_colour, expected_new_player_2_colour, expected_new_turn_num, expected_new_board_state", test_update_board_state_results)
def test_update_board_state(normalised_board_player_1: NormalisedBoard, normalised_board_player_2: NormalisedBoard, x: int, y: int, move_colour: Colour, expected_new_player_1_colour: Colour, expected_new_player_2_colour: Colour, expected_new_turn_num: int, expected_new_board_state: NormalisedBoard):
    normalised_board_player_1.update_board_state(
        move=Move(x, y), move_colour=move_colour)
    normalised_board_player_2.update_board_state(
        move=Move(x, y), move_colour=move_colour)

    # ==================================================

    actual_new_player_1_colour = normalised_board_player_1.our_colour
    actual_new_player_2_colour = normalised_board_player_2.our_colour

    assert actual_new_player_1_colour == expected_new_player_1_colour, f"Expect {expected_new_player_1_colour} but received: {actual_new_player_1_colour}"
    assert actual_new_player_2_colour == expected_new_player_2_colour, f"Expect {expected_new_player_2_colour} but received: {actual_new_player_2_colour}"

    # ==================================================

    actual_new_turn_num = normalised_board_player_1.turn
    actual_new_turn_num = normalised_board_player_2.turn

    assert actual_new_turn_num == expected_new_turn_num, f"Expect {expected_new_turn_num} but received: {actual_new_turn_num}"

    # ==================================================

    assert normalised_board_player_1 == expected_new_board_state[
        0], f"Expect {expected_new_board_state[0]} but received: {normalised_board_player_1}"
    assert normalised_board_player_2 == expected_new_board_state[
        1], f"Expect {expected_new_board_state[1]} but received: {normalised_board_player_2}"


@pytest.mark.parametrize("cell_ids, row_num, column_num, expected_coordinates", test_cell_ids_to_coordinates_results)
def test_cell_id_to_coordinates(normalised_board_player_temp, cell_ids: torch.Tensor, row_num: int, column_num: int, expected_coordinates: torch.Tensor):
    # Update board to match new dimension
    normalised_board_player_temp.row_num = row_num
    normalised_board_player_temp.column_num = column_num

    actual_coordinates = normalised_board_player_temp.cell_id_to_coordinates(
        cell_ids=cell_ids)

    assert torch.equal(
        actual_coordinates, expected_coordinates), f"Expect {expected_coordinates} but received: {actual_coordinates}"


@pytest.mark.parametrize("move_coordinates, expected_is_valid_move", test_is_valid_move_core_results)
def test_is_valid_move_core(normalised_board_player_temp, move_coordinates: torch.tensor, expected_is_valid_move: torch.tensor):
    actual_is_valid_move = normalised_board_player_temp.is_valid_move_core(
        move_coordinates=move_coordinates)

    assert torch.equal(actual_is_valid_move,
                       expected_is_valid_move), f"Expect {expected_is_valid_move} but received: {actual_is_valid_move}"


@pytest.mark.parametrize("move_probabilities, moves_made, expected_best_valid_move", test_get_best_valid_move_results)
def test_get_best_valid_move(normalised_board_player_temp, move_probabilities: torch.tensor, moves_made: list, expected_best_valid_move: Move):
    assert torch.sum(move_probabilities,
                     dim=0) == 1, f"Invalid move_probabilities (expect sum of probabilities to be 1): {torch.sum(move_probabilities, dim=0)}"

    # Set up board
    for move_made, move_colour in moves_made:
        normalised_board_player_temp.update_board_state(
            move=move_made, move_colour=move_colour)

    # Assertion
    actual_best_valid_move = normalised_board_player_temp.get_best_valid_move(
        move_probabilities=move_probabilities)

    assert actual_best_valid_move == expected_best_valid_move, f"Expect {expected_best_valid_move} but received: {actual_best_valid_move}"


if __name__ == "__main__":
    pytest.main()
