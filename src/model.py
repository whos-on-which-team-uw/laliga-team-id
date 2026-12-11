"""
Model definitions.

Club classifiers (input: a player crop of 96 x 48 pixels, output: one score per club):
    ColorMLP    - baseline: an MLP on a color histogram of the jersey (256 numbers)
    CNNModel    - our CNN: 3 convolution blocks + 2 fully connected layers
    ClubResNet  - ResNet-18 pretrained on ImageNet, last layer replaced (transfer learning)

Detector:
    load_detector - YOLOv8 (Ultralytics), fine-tuned for player / goalkeeper / referee / ball

The image models take uint8 images (N, 3, 96, 48) and normalize them themselves, so the saved
weights contain everything needed to use them.
"""

import torch
from torchvision.models import resnet18, ResNet18_Weights


class ColorMLP(torch.nn.Module):

    def __init__(self, input_dim, hidden1_dim, hidden2_dim, output_dim, dropout = 0.3):

        super(ColorMLP, self).__init__()

        self.layer1 = torch.nn.Linear(input_dim, hidden1_dim)
        self.layer2 = torch.nn.Linear(hidden1_dim, hidden2_dim)
        self.layer3 = torch.nn.Linear(hidden2_dim, output_dim)

        self.relu = torch.nn.ReLU()
        self.dropout = torch.nn.Dropout(p = dropout)

    def forward(self, x):

        out1 = self.dropout(self.relu(self.layer1(x)))
        out2 = self.dropout(self.relu(self.layer2(out1)))
        return self.layer3(out2)


class CNNModel(torch.nn.Module):

    def __init__(self, num_classes, channel_mean, channel_std, channels = 32, conv_dropout = 0.3, fc_dropout = 0.5):

        super(CNNModel, self).__init__()

        # Mean / std of each color channel over the training crops (stored with the weights)
        self.register_buffer('mean', torch.as_tensor(channel_mean, dtype = torch.float32).view(1, 3, 1, 1))
        self.register_buffer('std', torch.as_tensor(channel_std, dtype = torch.float32).view(1, 3, 1, 1))

        # Three blocks: conv -> batch norm -> relu -> max pool; each doubles the channels and halves height and width
        self.cnn1 = torch.nn.Conv2d(3, channels, kernel_size = 3, stride = 1, padding = 1)
        self.bn1 = torch.nn.BatchNorm2d(channels)
        self.cnn2 = torch.nn.Conv2d(channels, 2 * channels, kernel_size = 3, stride = 1, padding = 1)
        self.bn2 = torch.nn.BatchNorm2d(2 * channels)
        self.cnn3 = torch.nn.Conv2d(2 * channels, 4 * channels, kernel_size = 3, stride = 1, padding = 1)
        self.bn3 = torch.nn.BatchNorm2d(4 * channels)
        self.pool = torch.nn.MaxPool2d(kernel_size = 2)

        # After 3 poolings: (3, 96, 48) -> (4 * channels, 12, 6)
        self.fc1 = torch.nn.Linear(4 * channels * 12 * 6, 128)
        self.fc2 = torch.nn.Linear(128, num_classes)

        self.dropout1 = torch.nn.Dropout(p = conv_dropout)
        self.dropout2 = torch.nn.Dropout(p = fc_dropout)

    def forward(self, x):

        x = (x.float() / 255.0 - self.mean) / self.std   # uint8 pixels -> normalized floats

        x = self.pool(torch.nn.functional.relu(self.bn1(self.cnn1(x))))
        x = self.pool(torch.nn.functional.relu(self.bn2(self.cnn2(x))))
        x = self.pool(torch.nn.functional.relu(self.bn3(self.cnn3(x))))

        x = self.dropout1(x.reshape(x.size(0), -1))
        x = self.dropout2(torch.nn.functional.relu(self.fc1(x)))
        return self.fc2(x)   # CrossEntropyLoss applies softmax itself


class ClubResNet(torch.nn.Module):

    def __init__(self, num_classes, pretrained = True):

        super(ClubResNet, self).__init__()

        # Pretrained ResNets expect ImageNet normalization
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # ResNet-18 with ImageNet weights (pretrained = False when loading our own trained weights)
        self.resnet = resnet18(weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)

        # Replace the last layer: 1000 ImageNet classes -> our clubs
        self.resnet.fc = torch.nn.Linear(self.resnet.fc.in_features, num_classes)

    def forward(self, x):

        x = (x.float() / 255.0 - self.mean) / self.std
        x = torch.nn.functional.interpolate(x, size = (192, 96), mode = 'bilinear', align_corners = False)
        return self.resnet(x)


def load_club_classifier(path, num_classes, device):
    """Load the trained ResNet-18 club classifier from a checkpoint file."""
    model = ClubResNet(num_classes, pretrained = False).to(device)
    model.load_state_dict(torch.load(path, map_location = device))
    model.eval()
    return model


def load_detector(path):
    """Load the fine-tuned YOLO detector (classes: player, goalkeeper, referee, ball)."""
    from ultralytics import YOLO
    return YOLO(path)
