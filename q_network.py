import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class QNetwork(nn.Module):
    """
    Dueling CNN for Q-value approximation (Wang et al., 2016).

    Extends the DeepMind 2015 Nature CNN by splitting the fully connected
    layers into two separate streams:
        - Value stream V(s):    estimates how good it is to be in state s
        - Advantage stream A(s, a): estimates the relative advantage of each action

    The streams are combined using the identifiability formula:
        Q(s, a) = V(s) + A(s, a) − meanₐ'(A(s, a'))

    Subtracting the mean advantage ensures the value stream genuinely
    represents the state value (not shifted by an arbitrary constant),
    and improves learning stability by preventing the advantage stream
    from simply absorbing V(s) into its outputs.
    """
    def __init__(self, input_shape, num_actions):
        """
        Initializes the dueling network layers.

        Args:
            input_shape (tuple): The shape of the input state (e.g., (4, 84, 84)).
            num_actions (int): The number of possible actions.
        """
        super(QNetwork, self).__init__()

        # Assumes input is (Channels, Height, Width)
        # For Atari, input_shape is (4, 84, 84) -> (FrameStack, H, W)
        in_channels = input_shape[0]

        # Convolutional layers shared between both streams.
        # These layers learn to detect spatial features like the ball, paddle, and bricks.
        # Each layer progressively reduces spatial dimensions while increasing feature depth:
        #   Input:  (4, 84, 84)  -- 4 stacked grayscale frames
        #   conv1:  (32, 20, 20) -- large 8x8 filters with stride 4 capture coarse features
        #   conv2:  (64, 9, 9)   -- 4x4 filters with stride 2 capture mid-level patterns
        #   conv3:  (64, 7, 7)   -- 3x3 filters with stride 1 capture fine-grained details
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # Calculate the size of the flattened feature map after conv layers.
        # A dummy forward pass determines the output size dynamically, so the code
        # doesn't break if input_shape changes (e.g., different screen_size).
        # For (4, 84, 84) input: conv_out_size = 64 * 7 * 7 = 3136.
        dummy_input = torch.zeros(1, *input_shape)
        conv_out_size = self._get_conv_out(dummy_input)

        # --- Value Stream ---
        # Estimates V(s): a single scalar representing the value of being in state s.
        # Many states have similar value regardless of which action is chosen (e.g.,
        # when the ball is far from the paddle). The value stream captures this
        # shared component, so the advantage stream only needs to learn the
        # relative differences between actions.
        self.value_fc = nn.Linear(conv_out_size, 512)
        self.value_out = nn.Linear(512, 1)

        # --- Advantage Stream ---
        # Estimates A(s, a): how much better each action is relative to the average.
        # In many Atari states, the choice of action matters little (e.g., ball is
        # in mid-flight). The advantage stream can learn near-zero values for these
        # states, while the value stream handles the baseline Q-value.
        self.advantage_fc = nn.Linear(conv_out_size, 512)
        self.advantage_out = nn.Linear(512, num_actions)

    def _get_conv_out(self, x):
        """Helper function to calculate the output size of the conv layers."""
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        # Flatten the tensor, except for the batch dimension, to get the total size
        return int(np.prod(x.size()[1:]))

    def forward(self, x):
        """
        Defines the forward pass of the dueling network.

        The shared convolutional features are split into two streams, then
        recombined using the mean-centering formula from Wang et al. (2016):
            Q(s, a) = V(s) + A(s, a) − meanₐ'(A(s, a'))

        Args:
            x (torch.Tensor): The input batch of states.

        Returns:
            torch.Tensor: The Q-values for each action.
        """
        # Normalize pixel values from [0, 255] to [0.0, 1.0] for stable training
        # Doing this on the GPU here is faster than doing it on CPU before creating the tensor.
        x = x / 255.0

        # Pass through shared convolutional layers with ReLU activation
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Flatten the output from the conv layers into a 1D vector
        x = x.view(x.size(0), -1)

        # Value stream: shared conv features -> 512 hidden units -> scalar V(s)
        value = F.relu(self.value_fc(x))
        value = self.value_out(value)               # (batch, 1)

        # Advantage stream: shared conv features -> 512 hidden units -> A(s, a) per action
        advantage = F.relu(self.advantage_fc(x))
        advantage = self.advantage_out(advantage)   # (batch, num_actions)

        # Combine streams using the mean-centering formula:
        #   Q(s, a) = V(s) + A(s, a) − meanₐ'(A(s, a'))
        # Subtracting the mean advantage forces A to be zero on average,
        # which ensures V(s) corresponds to the true state value and
        # makes the decomposition identifiable (unique).
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)

        return q_values
