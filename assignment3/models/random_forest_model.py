
import numpy as np
from .base import DigitClassificationInterface


class RandomForestModel(DigitClassificationInterface):
    
    def __init__(self):
        super().__init__()
        
    def predict(self, image: np.ndarray) -> int:

        return np.random.randint(0, 10)
    
    def get_input_shape(self) -> tuple:

        return (784,)