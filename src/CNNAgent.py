import AgentBase
import torch
import torch.nn as nn
class CNNAgent(AgentBase):
    def __init__(self, bot_brain: nn.Module,
                 device: torch.device = torch.device("cpu")):
        super().__init__(bot_brain, game_size, device)