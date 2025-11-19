from src.agent.cheat_agent.cheat_agent import CheatAgent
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
