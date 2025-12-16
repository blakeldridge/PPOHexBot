import pytest
from src.opening.opening_c2 import OpeningC2

"""
Run command: python -m test.test_opening_c2
"""


@pytest.fixture(scope="module")
def opening_c2_module():
    # NOTE: The same OpeningC2 instance will be used for all tests in this file
    return OpeningC2()


@pytest.fixture
def opening_c2():
    return OpeningC2()

# ==========================================


# NOTE: Order matters here because we will be using the same instance of OpeningC2
# In the form of [opening_c2_module]
expected_opening_c2_modules = []
current_opening_c2_module = OpeningC2()

# Make a move
current_opening_c2_module.best_move(turn=1, opponent_move=None)
expected_opening_c2_modules.append(current_opening_c2_module)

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

test_rotate_cell_results = [
    # In the form of (original_coordinates, expected_coordinates)
    ((2, 1), (8, 9)),
    ((3, 7), (7, 3)),
    ((7, 6), (3, 4))
]

# ==========================================

test_best_move_results = [
    # In the form of ()
    ()
]

# ========================================================


@pytest.mark.parametrize("original_coordinates, expected_coordinates", test_rotate_cell_results)
def test_rotate_cell(opening_c2: OpeningC2, original_coordinates: tuple, expected_coordinates: tuple):
    actual_coordinates = opening_c2.rotate_cell(
        coordinates=original_coordinates)

    assert actual_coordinates == expected_coordinates, f"Expect {expected_coordinates} but received: {actual_coordinates}"


@pytest.mark.parametrize("", test_best_move_results)
def test_best_move(opening_c2: OpeningC2):
    pass


if __name__ == "__main__":
    pytest.main()
