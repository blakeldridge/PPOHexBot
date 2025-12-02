import pytest
from src.Colour import Colour
from src.Move import Move
from src.NormalisedBoard import NormalisedBoard

"""
Run command: python -m test.test_NormalisedBoard
"""

@pytest.fixture(scope="module")
def normalised_board():
    # NOTE: The same NormalisedBoard instance will be used for all tests in this file
    # From RED's perspective
    return NormalisedBoard()

# ==========================================

# Expect blue to rotate clockwise 90 so that everything goes from top to bottom
test_rotate_cell_coordinates_anticlockwise_90_results = [
    # In the form of (original_x, original_y, colour, row_num, column_num, (new_x, new_y))
    (0, 0, Colour.BLUE, 11, 11, (0, 10)),
    (3, 7, Colour.BLUE, 11, 11, (7, 7)),
    (5, 2, Colour.BLUE, 11, 11, (2, 5)),
    (0, 0, Colour.RED, 11, 11, (0, 0)),
    (3, 7, Colour.RED, 11, 11, (3, 7))
]

# ==========================================

test_rotate_cell_coordinates_clockwise_90_results = [
    # In the form of (original_x, original_y, colour, row_num, column_num, (new_x, new_y))
    (0, 0, Colour.BLUE, 11, 11, (10, 0)),
    (3, 7, Colour.BLUE, 11, 11, (3, 3)),
    (5, 2, Colour.BLUE, 11, 11, (8, 5)),
    (0, 0, Colour.RED, 11, 11, (0, 0)),
    (3, 7, Colour.RED, 11, 11, (3, 7))
]

# ==========================================

# NOTE: Order matters here because we will be using the same instance of NormalisedBoard
expected_board_states = []
# set_board_state() returns a deep copy
# From RED's perspective
current_normalised_board_red = NormalisedBoard()

# Make a move
current_normalised_board_red = current_normalised_board_red.set_board_state(0, 0, 1)
expected_board_states.append(current_normalised_board_red)

# # Make a move
# Swap move
current_normalised_board_red = current_normalised_board_red.set_board_state(0, 0, -1)
expected_board_states.append(current_normalised_board_red)

# Make a move
current_normalised_board_red = current_normalised_board_red.set_board_state(5, 7, 1)
expected_board_states.append(current_normalised_board_red)

# Make a move
current_normalised_board_red = current_normalised_board_red.set_board_state(4, 6, -1)
expected_board_states.append(current_normalised_board_red)

# Make a move
current_normalised_board_red = current_normalised_board_red.set_board_state(8, 2, 1)
expected_board_states.append(current_normalised_board_red)


test_update_board_state_results = [
    # In the form of (move_x, move_y, colour, new_turn_num, new_board_state)
    (0, 0, Colour.RED, 1, expected_board_states[0]), 
    (-1, -1, Colour.BLUE, 2, expected_board_states[1]), 
    (5, 7, Colour.RED, 3, expected_board_states[2]), 
    (6, 6, Colour.BLUE, 4, expected_board_states[3]), 
    (8, 2, Colour.RED, 5, expected_board_states[4])
]

# ==========================================
# TODO: Add unit test for is_valid_move()
test_is_valid_move_results = []

@pytest.mark.parametrize("x, y, colour, row_num, column_num, expected_final_coordinates", test_rotate_cell_coordinates_anticlockwise_90_results)
def test_rotate_cell_coordinates_anticlockwise_90(normalised_board, x: int, y: int, colour: Colour, row_num: int, column_num: int, expected_final_coordinates: tuple):
    actual_final_coordinates = normalised_board.rotate_cell_coordinates_anticlockwise_90(x=x, y=y, colour=colour, row_num=row_num, column_num=column_num)

    assert actual_final_coordinates == expected_final_coordinates, f"Expect {expected_final_coordinates} but received: {actual_final_coordinates}"

@pytest.mark.parametrize("x, y, colour, row_num, column_num, expected_final_coordinates", test_rotate_cell_coordinates_clockwise_90_results)
def test_rotate_cell_coordinates_clockwise_90(normalised_board, x: int, y: int, colour: Colour, row_num: int, column_num: int, expected_final_coordinates: tuple):
    actual_final_coordinates = normalised_board.rotate_cell_coordinates_clockwise_90(x=x, y=y, colour=colour, row_num=row_num, column_num=column_num)

    assert actual_final_coordinates == expected_final_coordinates, f"Expect {expected_final_coordinates} but received: {actual_final_coordinates}"

@pytest.mark.parametrize("x, y, colour, expected_new_turn_num, expected_new_board_state", test_update_board_state_results)
def test_update_board_state(normalised_board: NormalisedBoard, x: int, y: int, colour: Colour, expected_new_turn_num: int, expected_new_board_state: NormalisedBoard):
    normalised_board.update_board_state(Move(x, y), colour=colour)

    actual_new_turn_num = normalised_board.turn

    assert normalised_board == expected_new_board_state, f"Expect {expected_new_board_state} but received: {normalised_board}"
    assert actual_new_turn_num == expected_new_turn_num, f"Expect {expected_new_turn_num} but received: {actual_new_turn_num}"



if __name__ == "__main__":
    pytest.main()