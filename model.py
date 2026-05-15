# model.py
import torch.nn as nn


# ============================================================
# Parameters changed by editing this source code
# ============================================================

CONV1_CHANNELS = 16
CONV2_CHANNELS = 32

KERNEL_SIZE = 3

DROPOUT_RATE = 0.25

FC_HIDDEN_DIM = 128


class SimpleCNN(nn.Module):
    """
    Simple CNN for MNIST digit classification.

    Input:
        1 x 28 x 28 grayscale image

    Output:
        10-dimensional class logits

    Notes:
        - During training, the default values defined above are used.
        - During testing, the architecture can be reconstructed from
          the model_config saved in the checkpoint.
    """

    def __init__(
        self,
        conv1_channels: int = CONV1_CHANNELS,
        conv2_channels: int = CONV2_CHANNELS,
        kernel_size: int = KERNEL_SIZE,
        dropout_rate: float = DROPOUT_RATE,
        fc_hidden_dim: int = FC_HIDDEN_DIM
    ):
        super().__init__()

        if kernel_size <= 0:
            raise ValueError("kernel_size must be greater than 0.")

        if kernel_size % 2 == 0:
            raise ValueError("kernel_size should be an odd number, e.g., 3 or 5.")

        if not (0.0 <= dropout_rate < 1.0):
            raise ValueError("dropout_rate must be in [0.0, 1.0).")

        if conv1_channels <= 0 or conv2_channels <= 0:
            raise ValueError("Convolution channel sizes must be greater than 0.")

        if fc_hidden_dim <= 0:
            raise ValueError("fc_hidden_dim must be greater than 0.")

        self.model_config = {
            "conv1_channels": conv1_channels,
            "conv2_channels": conv2_channels,
            "kernel_size": kernel_size,
            "dropout_rate": dropout_rate,
            "fc_hidden_dim": fc_hidden_dim
        }

        padding = kernel_size // 2

        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=conv1_channels,
                kernel_size=kernel_size,
                padding=padding
            ),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(
                in_channels=conv1_channels,
                out_channels=conv2_channels,
                kernel_size=kernel_size,
                padding=padding
            ),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # 28x28 -> MaxPool -> 14x14 -> MaxPool -> 7x7
        flattened_dim = conv2_channels * 7 * 7

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_dim, fc_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(fc_hidden_dim, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
