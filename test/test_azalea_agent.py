from src.agent.azalea_agent.azalea_agent import AzaleaAgent
from src.Colour import Colour
import pytest

"""
Run command: python -m test.test_azalea_agent
"""


@pytest.fixture(scope="module")
def normalised_azalea_agent_player_1():
    # NOTE: The same AzaleaAgent instance will be used for all tests in this file
    return AzaleaAgent(Colour.RED)


@pytest.fixture(scope="module")
def normalised_azalea_agent_player_2():
    # NOTE: The same AzaleaAgent instance will be used for all tests in this file
    return AzaleaAgent(Colour.BLUE)


@pytest.fixture
def normalised_azalea_agent_temp():
    return AzaleaAgent(Colour.RED)

# ==========================================


test_to_int_coordinates_results = [
    # In the form of (raw_coordinates in the form of (x, y), expected_int_coordinates in the form of (x, y))
    (("a", 1), (0, 0)),
    (("b", 2), (1, 1)),
    (("c", 3), (2, 2)),
    (("d", 4), (3, 3)),
    (("e", 5), (4, 4)),
    (("f", 6), (5, 5)),
    (("g", "7"), (6, 6)),
    (("h", "8"), (7, 7)),
    (("i", "9"), (8, 8)),
    (("j", "10"), (9, 9)),
    (("k", "11"), (10, 10))
]

# ==========================================


test_to_raw_coordinates_results = [
    # In the form of (int_coordinates in the form of (x, y), expected_raw_coordinates in the form of (x, y))
    ((0, 0), ("a", 1)),
    ((1, 1), ("b", 2)),
    ((2, 2), ("c", 3)),
    ((3, 3), ("d", 4)),
    ((4, 4), ("e", 5)),
    ((5, 5), ("f", 6)),
    ((6, 6), ("g", 7)),
    ((7, 7), ("h", 8)),
    ((8, 8), ("i", 9)),
    ((9, 9), ("j", 10)),
    ((10, 10), ("k", 11))
]

# ========================================================


@pytest.mark.parametrize("raw_coordinates, expected_int_coordinates", test_to_int_coordinates_results)
def test_to_int_coordinates(raw_coordinates: tuple, expected_int_coordinates: tuple):
    actual_int_coordinates = AzaleaAgent.to_int_coordinates(
        raw_coordinates=raw_coordinates)

    assert actual_int_coordinates == expected_int_coordinates, f"Expect {expected_int_coordinates} but received: {actual_int_coordinates}"


@pytest.mark.parametrize("int_coordinates, expected_raw_coordinates", test_to_raw_coordinates_results)
def test_to_raw_coordinates(int_coordinates: tuple, expected_raw_coordinates: tuple):
    actual_raw_coordinates = AzaleaAgent.to_raw_coordinates(
        int_coordinates=int_coordinates)

    assert actual_raw_coordinates == expected_raw_coordinates, f"Expect {expected_raw_coordinates} but received: {actual_raw_coordinates}"


if __name__ == "__main__":
    pytest.main()
