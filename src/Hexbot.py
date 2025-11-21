import torch
import torch.nn as nn
import torch.nn.functional as F

import time

class CNNBot(nn.Module):
    def __init__(self):
        super(CNNBot, self).__init__()

        # convulational layer
        self.conv1 = nn.Conv2d(1, 32, 5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)

        # fully connected layer
        self.fc = nn.Sequential(
            nn.Linear(64 * 2 * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        
        # output layer
        self.move_predict = nn.Linear(128, 121)
        self.eval_predict = nn.Linear(128, 1)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x)
        x = self.fc(x)
        move = self.move_predict(x)
        eval = self.eval_predict(x)
        return (move, eval)
    

if __name__ == "__main__":

    # test cnn bot runs correctly
    b = CNNBot()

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
    b.eval()
    print("----- MODEL OUTPUT -----")
    print(b(tensor_11x11.reshape(1, 1, 11, 11)))
    print("------------------------")
    e = time.time()
    print(f"Time Taken : {(e - s):.2f} secs")