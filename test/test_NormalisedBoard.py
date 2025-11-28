import pytest
from src.Colour import Colour
from src.NormalisedBoard import NormalisedBoard

"""
Run command: python -m test.test_NormalisedBoard
"""

@pytest.fixture
def normalised_board():
    # Colour here does not matter
    return NormalisedBoard(Colour.BLUE, Colour.RED)

# Expect blue to rotate clockwise 90 so that everything goes from top to bottom
test_rotate_cell_coordinates_anticlockwise_90_results = [
    (0, 0, Colour.BLUE, 11, 11, (0, 10)),
    (3, 7, Colour.BLUE, 11, 11, (7, 7)),
    (5, 2, Colour.BLUE, 11, 11, (2, 5)),
    (0, 0, Colour.RED, 11, 11, (0, 0)),
    (3, 7, Colour.RED, 11, 11, (3, 7))
]

test_rotate_cell_coordinates_clockwise_90_results = [
    (0, 0, Colour.BLUE, 11, 11, (10, 0)),
    (3, 7, Colour.BLUE, 11, 11, (3, 3)),
    (5, 2, Colour.BLUE, 11, 11, (8, 5)),
    (0, 0, Colour.RED, 11, 11, (0, 0)),
    (3, 7, Colour.RED, 11, 11, (3, 7))
]

test_update_board_state_results = [
    ...
]

test_is_valid_move_results = []

@pytest.mark.parametrize("x, y, colour, row_num, column_num, expected_final_coordinates", test_rotate_cell_coordinates_anticlockwise_90_results)
def test_rotate_cell_coordinates_anticlockwise_90(normalised_board, x: int, y: int, colour: Colour, row_num: int, column_num: int, expected_final_coordinates: tuple):
    actual_final_coordinates = normalised_board.rotate_cell_coordinates_anticlockwise_90(x=x, y=y, colour=colour, row_num=row_num, column_num=column_num)

    assert actual_final_coordinates == expected_final_coordinates, f"Expect {expected_final_coordinates} but received: {actual_final_coordinates}"

@pytest.mark.parametrize("x, y, colour, row_num, column_num, expected_final_coordinates", test_rotate_cell_coordinates_clockwise_90_results)
def test_rotate_cell_coordinates_clockwise_90(normalised_board, x: int, y: int, colour: Colour, row_num: int, column_num: int, expected_final_coordinates: tuple):
    actual_final_coordinates = normalised_board.rotate_cell_coordinates_clockwise_90(x=x, y=y, colour=colour, row_num=row_num, column_num=column_num)

    assert actual_final_coordinates == expected_final_coordinates, f"Expect {expected_final_coordinates} but received: {actual_final_coordinates}"

# @pytest.mark.parametrize("x, y, colour, row_num, column_num, expected_final_coordinates", test_rotate_cell_coordinates_results)
# def test_update_board_state(normalised_board):
#     # TOOD: Update
#     pass


if __name__ == "__main__":
    pytest.main()