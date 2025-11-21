from src.agent.cheat_agent.cheat_agent import CheatAgent
from src.agent.crash_agent.crash_agent import CrashAgent
from src.agent.mcts_agent.mcts_agent import MCTSAgent
from src.agent.naive_agent.native_agent import NaiveAgent
from src.agent.swapper_agent.swapper_agent import SwapperAgent
from src.agent.valid_agent.valid_agent import ValidAgent
from src.Colour import Colour

"""
A factory class to generate different agents that act as opponents
Invoke make_move(...) to get the move made by the agent
"""


class OpponentGenerator:
    def __init__(self):
        pass

    @classmethod
    def cheat_agent(cls, colour: Colour) -> CheatAgent:
        return CheatAgent(colour=colour)

    @classmethod
    def crash_agent(cls, colour: Colour) -> CrashAgent:
        return CrashAgent(colour=colour)

    @classmethod
    def mcts_agent(cls, colour: Colour) -> MCTSAgent:
        return MCTSAgent(colour=colour)

    @classmethod
    def naive_agent(cls, colour: Colour) -> NaiveAgent:
        return NaiveAgent(colour=colour)

    @classmethod
    def swapper_agent(cls, colour: Colour) -> SwapperAgent:
        return SwapperAgent(colour=colour)

    @classmethod
    def valid_agent(cls, colour: Colour) -> ValidAgent:
        return ValidAgent(colour=colour)

    @classmethod
    def alpha_beta_min_max_agent(cls, colour: Colour):
        # TODO: To be updated
        return None

    @classmethod
    def davies_n_agent(cls, colour: Colour, n: int):
        """
        :param: n: If you want to use davies 1, set n = 1
        """
        # TODO: To be updated
        return None

    @classmethod
    def mlp_agent(cls, colour: Colour):
        # TODO: To be updated
        return None

    @classmethod
    def cnn_agent(cls, colour: Colour):
        # TODO: To be updated
        return None

    @classmethod
    def vision_transformer_agent(cls, colour: Colour):
        # TODO: To be updated
        return None
