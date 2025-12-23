import torch.nn as nn
import numpy as np

from .base import DigitClassificationInterface


class CNNModel(DigitClassificationInterface):
    def __init__(self):
        self.model = self._build_model()

    def _build_model(self):
        class SimpleCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
                self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
                self.pool = nn.MaxPool2d(2, 2)
                self.fc1 = nn.Linear(64 * 7 * 7, 128)
                self.fc2 = nn.Linear(128, 10)
                self.relu = nn.ReLU()
                self.dropout = nn.Dropout(0.25)
                
            def forward(self, x):
                x = self.pool(self.relu(self.conv1(x)))
                x = self.pool(self.relu(self.conv2(x)))
                x = x.view(-1, 64 * 7 * 7)
                x = self.relu(self.fc1(x))
                x = self.dropout(x)
                x = self.fc2(x)
                return x
        
        return SimpleCNN()
    
    def predict(self, image):

        return np.random.randint(0, 10)
    
    def get_input_shape(self):

        return (28, 28, 1)
