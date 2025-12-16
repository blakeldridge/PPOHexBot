import pytest
from src.opening.opening_c2 import OpeningC2

"""
Run command: python -m test.test_opening_c2
"""


@pytest.fixture
def opening_c2():
    return OpeningC2()


# ==========================================

test_rotate_cell_results = [
    # In the form of (original_coordinates, expected_coordinates)
    ((2, 1), (8, 9)),
    ((3, 7), (7, 3)),
    ((7, 6), (3, 4))
]

# ==========================================

test_best_move_results_follow_not_rotate = [
    # In the form of (opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board)
    (None, 1, (2, 1), True, False),
    ((2, 1), 2, (3, 7), True, False),
    ((3, 7), 3, (7, 6), True, False),
    ((7, 6), 4, (7, 3), True, False)
]

# ========================================================


@pytest.mark.parametrize("original_coordinates, expected_coordinates", test_rotate_cell_results)
def test_rotate_cell(opening_c2: OpeningC2, original_coordinates: tuple, expected_coordinates: tuple):
    actual_coordinates = opening_c2.rotate_cell(
        coordinates=original_coordinates)

    assert actual_coordinates == expected_coordinates, f"Expect {expected_coordinates} but received: {actual_coordinates}"


@pytest.mark.parametrize("opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board", test_best_move_results_follow_not_rotate)
def test_best_move_follow_not_rotate(opening_c2: OpeningC2, opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board):
    actual_best_move = opening_c2.best_move(
        turn=turn, opponent_move=opponent_move)

    assert actual_best_move == expected_best_move, f"Expect {expected_best_move} but received: {actual_best_move}"
    assert opening_c2.is_following_opening == expected_is_following_opening, f"Expect {expected_is_following_opening} but received: {opening_c2.is_following_opening}"
    assert opening_c2.rotate_board == expected_rotate_board, f"Expect {expected_rotate_board} but received: {opening_c2.rotate_board}"


if __name__ == "__main__":
    pytest.main()
