import re
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move
import subprocess


"""
Start container in detached mode first
docker run --rm -dit -v .\data\model:/app/models --name azalea-agent azalea-agent
"""


class AzaleaAgent(AgentBase):
    def __init__(self, colour: Colour):
        super().__init__(colour)

        # Constant
        self.MODEL_NAME = f"hex11-20180712-3362.policy.pth"

        self.__is_first_player = False
        # NOTE: No -t as we are not typing to the terminal
        self.__commands = ["docker", "exec", "-i", "azalea-agent", "python",
                           "-u", "-m", "azalea.play_cli", f"models/{self.MODEL_NAME}"]

        # For interacting with container
        self.__process = subprocess.Popen(
            self.__commands,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

    @property
    def is_first_player(self) -> bool:
        return self.__is_first_player

    @is_first_player.setter
    def is_first_player(self, is_first_player: bool) -> None:
        if is_first_player:
            self.__commands = ["docker", "exec", "-i", "azalea-agent", "python",
                               "-u", "-m", "azalea.play_cli", f"models/{self.MODEL_NAME}", "--first"]
        else:
            self.__commands = ["docker", "exec", "-i", "azalea-agent", "python",
                               "-u", "-m", "azalea.play_cli", f"models/{self.MODEL_NAME}"]

        self.__is_first_player = is_first_player

    @property
    def commands(self) -> list:
        return self.__commands

    @classmethod
    def to_normalised_coordinates(cls, raw_coordinates: tuple) -> tuple:
        """
        Convert coordinates from raw form to normalised form
        Coordinates in the form of (x, y)
        Raw form example: ("e", 7)
        Normalised form example: (4, 6)

        :param raw_coordinates: The raw form of coordinates, e.g. ("e", 7)
        :return: The normalised form of coordinates, e.g. (4, 6)
        """
        # Error checking
        assert len(
            raw_coordinates) == 2, f"Invalid raw coordinates format (expect in the form of (x, y)): {raw_coordinates}"
        assert isinstance(
            raw_coordinates[0], str), f"Invalid type of raw x-coordinate (expect string): {raw_coordinates[0]} has type {type(raw_coordinates[0])}"
        assert isinstance(
            raw_coordinates[1], int), f"Invalid type of raw y-coordinate (expect int): {raw_coordinates[1]} has type {type(raw_coordinates[1])}"

        BASE_RAW_X = ord("a")

        normalised_x = ord(raw_coordinates[0].lower()) - BASE_RAW_X
        normalised_y = raw_coordinates[1] - 1

        return (normalised_x, normalised_y)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """
        TODO: Need to handle swap move manually because Azalea does not support swap move
        """
        pass
