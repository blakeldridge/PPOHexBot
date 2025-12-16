import pytest
from src.opening.opening_c2 import OpeningC2

"""
Run command: python -m test.test_opening_c2
"""


@pytest.fixture(scope="module")
def opening_c2():
    """
    Same instance for all test cases in the same unit test
    Difference instances for test cases in different unit tests

    NOTE: Currently, the above description is incorrect but it is what we want to achieve
    NOTE: For now, a terrible solution has been used but is not good software engineering
    """
    return OpeningC2()


# ==========================================

test_rotate_cell_results = [
    # In the form of (original_coordinates, expected_coordinates)
    ((2, 1), (8, 9)),
    ((3, 7), (7, 3)),
    ((7, 6), (3, 4)),
    (None, None)
]

# ==========================================

test_best_move_results_follow_not_rotate = [
    # In the form of (opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board)
    (None, 1, (2, 1), True, False),
    ((2, 1), 2, (3, 7), True, False),
    ((3, 7), 3, (7, 6), True, False),
    ((7, 6), 4, (7, 3), True, False)
]

test_best_move_results_follow_extended_not_rotate = [
    # In the form of (opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board)
    (None, 1, (2, 1), True, False),
    ((2, 1), 2, (3, 7), True, False),
    ((3, 7), 3, (7, 6), True, False),
    ((7, 6), 4, (7, 3), True, False),
    ((7, 3), 5, None, False, False)
]

test_best_move_results_follow_extended_rotate = [
    # In the form of (opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board)
    ((8, 9), 2, (7, 3), True, True),
    ((7, 3), 3, (3, 4), True, True),
    ((3, 4), 4, (3, 7), True, True),
    ((3, 7), 5, None, False, True)
]

test_best_move_results_follow_rotate = [
    # In the form of (opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board)
    ((8, 9), 2, (7, 3), True, True),
    ((7, 3), 3, (3, 4), True, True),
    ((3, 4), 4, (3, 7), True, True)
]

test_best_move_results_not_follow_start_not_rotate = [
    # In the form of (opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board)
    (None, 1, (2, 1), True, False),
    # Stop follow opening
    ((3, 1), 2, None, False, False),
    ((3, 7), 3, None, False, False),
    ((7, 6), 4, None, False, False)
]

test_best_move_results_not_follow_start_rotate = [
    # In the form of (opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board)
    (None, 1, (8, 9), True, True),
    # Stop follow opening
    ((7, 9), 2, None, False, True),
    ((7, 3), 3, None, False, True),
    ((3, 4), 4, None, False, True)
]

test_best_move_results_not_follow_middle_not_rotate = [
    # In the form of (opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board)
    (None, 1, (2, 1), True, False),
    ((2, 1), 2, (3, 7), True, False),
    # Stop follow opening
    ((4, 7), 3, None, False, False),
    ((7, 6), 4, (7, 3), False, False)
]

test_best_move_results_not_follow_middle_rotate = [
    # In the form of (opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board)
    ((8, 9), 2, (7, 3), True, True),
    # Stop follow opening
    ((6, 3), 3, None, False, True),
    ((3, 4), 4, (3, 7), False, True)
]

# ========================================================


@pytest.mark.parametrize("original_coordinates, expected_coordinates", test_rotate_cell_results)
def test_rotate_cell(opening_c2: OpeningC2, original_coordinates: tuple, expected_coordinates: tuple):
    actual_coordinates = opening_c2.rotate_cell(
        coordinates=original_coordinates)

    assert actual_coordinates == expected_coordinates, f"Expect {expected_coordinates} but received: {actual_coordinates}"


@pytest.mark.skip("Not finished")
@pytest.mark.parametrize("opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board", test_best_move_results_follow_extended_not_rotate)
def test_best_move_follow_extended_not_rotate(opening_c2: OpeningC2, opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board):
    if turn == 1:
        # opening_c2 has a scope "module" so different unit tests share the same instance
        # This is like a temporary fix (terrible fix)
        opening_c2.rotate_board = False
        opening_c2.is_following_opening = True

    actual_best_move = opening_c2.best_move(
        turn=turn, opponent_move=opponent_move)

    assert actual_best_move == expected_best_move, f"Expect {expected_best_move} but received: {actual_best_move}"
    assert opening_c2.is_following_opening == expected_is_following_opening, f"Expect {expected_is_following_opening} but received: {opening_c2.is_following_opening}"
    assert opening_c2.rotate_board == expected_rotate_board, f"Expect {expected_rotate_board} but received: {opening_c2.rotate_board}"


@pytest.mark.skip("Not finished")
@pytest.mark.parametrize("opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board", test_best_move_results_follow_extended_rotate)
def test_best_move_follow_extended_rotate(opening_c2: OpeningC2, opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board):
    if turn == 2:
        # Simulate that first move has set rotate_board = True
        opening_c2.rotate_board = True
        opening_c2.is_following_opening = True

    actual_best_move = opening_c2.best_move(
        turn=turn, opponent_move=opponent_move)

    assert actual_best_move == expected_best_move, f"Expect {expected_best_move} but received: {actual_best_move}"
    assert opening_c2.is_following_opening == expected_is_following_opening, f"Expect {expected_is_following_opening} but received: {opening_c2.is_following_opening}"
    assert opening_c2.rotate_board == expected_rotate_board, f"Expect {expected_rotate_board} but received: {opening_c2.rotate_board}"


@pytest.mark.parametrize("opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board", test_best_move_results_follow_not_rotate)
def test_best_move_follow_not_rotate(opening_c2: OpeningC2, opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board):
    if turn == 1:
        # opening_c2 has a scope "module" so different unit tests share the same instance
        # This is like a temporary fix (terrible fix)
        opening_c2.rotate_board = False
        opening_c2.is_following_opening = True

    actual_best_move = opening_c2.best_move(
        turn=turn, opponent_move=opponent_move)

    assert actual_best_move == expected_best_move, f"Expect {expected_best_move} but received: {actual_best_move}"
    assert opening_c2.is_following_opening == expected_is_following_opening, f"Expect {expected_is_following_opening} but received: {opening_c2.is_following_opening}"
    assert opening_c2.rotate_board == expected_rotate_board, f"Expect {expected_rotate_board} but received: {opening_c2.rotate_board}"


@pytest.mark.parametrize("opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board", test_best_move_results_follow_rotate)
def test_best_move_follow_rotate(opening_c2: OpeningC2, opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board):
    if turn == 2:
        # Simulate that first move has set rotate_board = True
        opening_c2.rotate_board = True
        opening_c2.is_following_opening = True

    actual_best_move = opening_c2.best_move(
        turn=turn, opponent_move=opponent_move)

    assert actual_best_move == expected_best_move, f"Expect {expected_best_move} but received: {actual_best_move}"
    assert opening_c2.is_following_opening == expected_is_following_opening, f"Expect {expected_is_following_opening} but received: {opening_c2.is_following_opening}"
    assert opening_c2.rotate_board == expected_rotate_board, f"Expect {expected_rotate_board} but received: {opening_c2.rotate_board}"


@pytest.mark.parametrize("opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board", test_best_move_results_not_follow_start_not_rotate)
def test_best_move_not_follow_start_not_rotate(opening_c2: OpeningC2, opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board):
    if turn == 1:
        # opening_c2 has a scope "module" so different unit tests share the same instance
        # This is like a temporary fix (terrible fix)
        opening_c2.rotate_board = False
        opening_c2.is_following_opening = True

    actual_best_move = opening_c2.best_move(
        turn=turn, opponent_move=opponent_move)

    assert actual_best_move == expected_best_move, f"Expect {expected_best_move} but received: {actual_best_move}"
    assert opening_c2.is_following_opening == expected_is_following_opening, f"Expect {expected_is_following_opening} but received: {opening_c2.is_following_opening}"
    assert opening_c2.rotate_board == expected_rotate_board, f"Expect {expected_rotate_board} but received: {opening_c2.rotate_board}"


@pytest.mark.skip("Not finished")
@pytest.mark.parametrize("opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board", test_best_move_results_not_follow_start_rotate)
def test_best_move_not_follow_start_rotate(opening_c2: OpeningC2, opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board):
    if turn == 2:
        # Simulate that first move has set rotate_board = True
        opening_c2.rotate_board = True
        opening_c2.is_following_opening = True

    actual_best_move = opening_c2.best_move(
        turn=turn, opponent_move=opponent_move)

    assert actual_best_move == expected_best_move, f"Expect {expected_best_move} but received: {actual_best_move}"
    assert opening_c2.is_following_opening == expected_is_following_opening, f"Expect {expected_is_following_opening} but received: {opening_c2.is_following_opening}"
    assert opening_c2.rotate_board == expected_rotate_board, f"Expect {expected_rotate_board} but received: {opening_c2.rotate_board}"


@pytest.mark.skip("Not finished")
@pytest.mark.parametrize("opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board", test_best_move_results_not_follow_middle_not_rotate)
def test_best_move_not_follow_middle_not_rotate(opening_c2: OpeningC2, opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board):
    if turn == 1:
        # opening_c2 has a scope "module" so different unit tests share the same instance
        # This is like a temporary fix (terrible fix)
        opening_c2.rotate_board = False
        opening_c2.is_following_opening = True

    actual_best_move = opening_c2.best_move(
        turn=turn, opponent_move=opponent_move)

    assert actual_best_move == expected_best_move, f"Expect {expected_best_move} but received: {actual_best_move}"
    assert opening_c2.is_following_opening == expected_is_following_opening, f"Expect {expected_is_following_opening} but received: {opening_c2.is_following_opening}"
    assert opening_c2.rotate_board == expected_rotate_board, f"Expect {expected_rotate_board} but received: {opening_c2.rotate_board}"


@pytest.mark.skip("Not finished")
@pytest.mark.parametrize("opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board", test_best_move_results_not_follow_middle_rotate)
def test_best_move_not_follow_middle_rotate(opening_c2: OpeningC2, opponent_move, turn, expected_best_move, expected_is_following_opening, expected_rotate_board):
    if turn == 2:
        # Simulate that first move has set rotate_board = True
        opening_c2.rotate_board = True
        opening_c2.is_following_opening = True

    actual_best_move = opening_c2.best_move(
        turn=turn, opponent_move=opponent_move)

    assert actual_best_move == expected_best_move, f"Expect {expected_best_move} but received: {actual_best_move}"
    assert opening_c2.is_following_opening == expected_is_following_opening, f"Expect {expected_is_following_opening} but received: {opening_c2.is_following_opening}"
    assert opening_c2.rotate_board == expected_rotate_board, f"Expect {expected_rotate_board} but received: {opening_c2.rotate_board}"


if __name__ == "__main__":
    pytest.main()
