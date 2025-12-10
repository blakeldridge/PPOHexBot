from tensordict import TensorDict
import torch
import torch.nn as nn
import torch.nn.functional as F
import tensordict
from tensordict.nn import TensorDictModule, TensorDictSequential, InteractionType
from torchrl.modules import ActorValueOperator, ValueOperator, Actor, ProbabilisticActor, MaskedCategorical
from torch.distributions import Categorical
from torchrl.envs.utils import ExplorationType, set_exploration_type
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

    def forward(self, x, args): # This gets called with other arguments at some point.
        is_super_batched = x.ndim == 5
        prev_shape = x.shape
        if is_super_batched:
            x = torch.flatten(x,start_dim=0,end_dim=1)
        # x = torch.flatten(x,start_dim=-5,end_dim=-4) # Let's see if this throws an error when there aren't that many.
        x = self.stem(x)
        
        x = self.res_blocks(x)
        x = torch.flatten(x,start_dim=-3) # I'm going to assume the batch dimension is dimension 0 (but it may not be there), then it's the channel dimension, then the board height, then width
        # Now that I've actually gotten into the training loop, I've seen that when it does sub_batches, the input size is (sub_batch_size, frames_per_batch,1(for the channels),11,11)
        # So I need to go flatten that down
        x = self.fc(x)
        # x = torch.reshape(x,(*prev_shape,128))
        if is_super_batched:
            x = torch.reshape(x,(prev_shape[0],prev_shape[1],-1)) # The -1 just fills in the rest, which should be the dimension of the last Linear layer
        return x

class Policy(nn.Module):
    def __init__(self):
        super(Policy, self).__init__()
        self.policy = nn.Linear(128, 121)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x = torch.sigmoid(self.policy(x))
        x = self.softmax(x)
        # logs = torch.log(x)
        return x # , logs
    
class Value(nn.Module):
    def __init__(self):
        super(Value, self).__init__()
        self.value = nn.Linear(128, 1)

    def forward(self, x):
        return self.value(x)


# I can't get this to work right now
# class CustomCategorical(Categorical):
#     def __init__(self,probs, observation,turn_num):
#         #Time to mask out invalid moves
#         observation = torch.flatten(observation,start_dim=-3)
#         observation = observation.add(0)
#         num_non_zero = torch.count_nonzero(observation,dim=-1)
        
#         mask = (observation == 0)
#         normalised_probs = probs * mask.float()
#         normalised_probs[~mask] = -torch.inf
#         softmax = nn.Softmax(dim=-1)
#         normalised_probs = softmax(normalised_probs)
#         super().__init__(probs=normalised_probs)
    
#     @property
#     def deterministic_sample(self):
#         return self.probs.argmax(dim=-1)


class CNNBot():
    def __init__(self, layers):
        common = TensorDictModule(Common(layers), in_keys=["observation","mask"], out_keys=["hidden"])
        # policy_head = Actor(Policy(), in_keys=["hidden"] , out_keys=["action","action_log_prob"])
        policy_module = TensorDictModule(Policy(), in_keys=["hidden"], out_keys=["probs"])
        policy_head = ProbabilisticActor(policy_module, 
                                         in_keys=["probs","mask"],
                                         out_keys=["action"],
                                         return_log_prob=True,
                                         default_interaction_type=InteractionType.RANDOM,
                                         distribution_class=MaskedCategorical)
        value_head = ValueOperator(Value(), in_keys=["hidden"])
        self.model = ActorValueOperator(common, policy_head, value_head)
    
    def get_model(self):
        return self.model

if __name__ == "__main__":
    device = torch.accelerator.current_accelerator()
    if device == None:
        device = "cpu"
    
    # test cnn bot runs correctly
    b = CNNBot(4)

    tensor_11x11 = torch.tensor([
        [ 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        [ 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        [ 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        [ 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        [ 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        [ 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        [ 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        [ 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        [ 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        [ 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1.],
        [ 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]])
    tensor_11x11 = tensor_11x11.to(device)
    mask = tensor_11x11 == 0
    mask.to(device)
    model = b.get_model()
    model.eval()
    actor = model.get_policy_operator()
    actor.eval()
    actor.to(device)
    for p in actor.parameters():
        print(p.device)
        print(p)
    tensor_11x11 = torch.unsqueeze(tensor_11x11,0)
    
    mask = torch.flatten(mask)
    dummy = TensorDict({"observation": tensor_11x11, "mask":mask})
    result = actor(dummy)
    print(result)
    print(result['action'])
    print((result['probs'] * mask.int()).argmax())
    
    # print(tensordict.nn.probabilistic.interaction_type())
    with torch.no_grad():
        # result = actor(dummy)
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            print(tensordict.nn.probabilistic.interaction_type())
            print(type(tensordict.nn.probabilistic.interaction_type()))
            print(tensordict.nn.probabilistic.interaction_type() == InteractionType.DETERMINISTIC)
            for i in range(10):
                result = actor(dummy)
                print(result['action'])
                num = result['action'].item()
                row = num // 11
                col = num % 11
                if tensor_11x11[0,row, col].item() != 0:
                    print("The masking didn't work")
            print(result['probs'])
            
            print("\n")
    
        print("\n\n")
        for i in range(10):
                print(actor(dummy)['action'])
    # This shows how you get a different action out every time you run the model, if it's exploring non-deterministically
    # Action is a single item though, which does not work in our case, since we need to mask out invalid moves. 
    # Meaning, I'll probably have to ignore that action, take a separate categorical sample from the model after masking out invalid probs, and use that instead.

    # s = time.time()

    # print("----- MODEL OUTPUT -----")
    # print(b.get_model()(tensor_11x11.reshape(1, 1, 11, 11)))
    # print("------------------------")
    # e = time.time()
    # print(f"Time Taken : {(e - s):.2f} secs")