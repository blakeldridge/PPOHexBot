import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict.nn import TensorDictModule, TensorDictSequential
from torchrl.modules import ActorValueOperator
import time

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = self.relu(out + x)
        return out

class Common(nn.Module):
    def __init__(self, layers):
        super(Common, self).__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.ReLU()
        )

        # residual layer
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(64) for _ in range(layers)]
        )

        # fully connected layer
        self.fc = nn.Sequential(
            nn.Linear(64 * 11 * 11, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.res_blocks(x)
        x = torch.flatten(x,start_dim=-3) # I'm going to assume the batch dimension is dimension 0 (but it may not be there), then it's the channel dimension, then the board height, then width
        x = self.fc(x)
        return x

class Policy(nn.Module):
    def __init__(self):
        super(Policy, self).__init__()
        self.policy = nn.Linear(128, 121)
        self.softmax = nn.Softmax()

    def forward(self, x):
        x = torch.sigmoid(self.policy(x))
        return self.softmax(x)
    
class Value(nn.Module):
    def __init__(self):
        super(Value, self).__init__()
        self.value = nn.Linear(128, 1)

    def forward(self, x):
        return self.value(x)

class CNNBot():
    def __init__(self, layers):
        common = TensorDictModule(Common(layers), in_keys=["observation"], out_keys=["hidden"])
        policy_head = TensorDictModule(Policy(), in_keys=["hidden"], out_keys=["action"])
        value_head = TensorDictModule(Value(), in_keys=["hidden"], out_keys=["value"])
        self.model = ActorValueOperator(common, policy_head, value_head)
    
    def get_model(self):
        return self.model

if __name__ == "__main__":

    # test cnn bot runs correctly
    b = CNNBot(4)

    tensor_11x11 = torch.tensor([
        [0.384, 0.912, 0.157, 0.623, 0.471, 0.802, 0.295, 0.118, 0.640, 0.529, 0.777],
        [0.944, 0.036, 0.285, 0.701, 0.850, 0.214, 0.569, 0.991, 0.452, 0.303, 0.667],
        [0.128, 0.483, 0.730, 0.359, 0.914, 0.266, 0.051, 0.790, 0.600, 0.845, 0.408],
        [0.271, 0.555, 0.917, 0.443, 0.722, 0.008, 0.633, 0.384, 0.975, 0.515, 0.142],
        [0.507, 0.699, 0.320, 0.934, 0.186, 0.764, 0.431, 0.208, 0.861, 0.296, 0.049],
        [0.640, 0.414, 0.758, 0.502, 0.007, 0.841, 0.318, 0.953, 0.229, 0.773, 0.564],
        [0.095, 0.621, 0.887, 0.271, 0.460, 0.349, 0.909, 0.572, 0.112, 0.396, 0.718],
        [0.830, 0.225, 0.672, 0.145, 0.998, 0.584, 0.353, 0.939, 0.464, 0.690, 0.374],
        [0.218, 0.792, 0.302, 0.574, 0.406, 0.871, 0.639, 0.099, 0.523, 0.956, 0.288],
        [0.457, 0.347, 0.889, 0.264, 0.905, 0.682, 0.374, 0.551, 0.017, 0.808, 0.623],
        [0.732, 0.165, 0.941, 0.309, 0.778, 0.497, 0.590, 0.416, 0.843, 0.256, 0.987]
    ])

    s = time.time()

    print("----- MODEL OUTPUT -----")
    print(b.get_model()(tensor_11x11.reshape(1, 1, 11, 11)))
    print("------------------------")
    e = time.time()
    print(f"Time Taken : {(e - s):.2f} secs")