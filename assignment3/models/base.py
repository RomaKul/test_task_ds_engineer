from abc import ABC, abstractmethod
import numpy as np

class DigitClassificationInterface(ABC):
    @abstractmethod
    def predict(self, image: np.ndarray) -> int:
        pass
    
    @abstractmethod
    def get_input_shape(self) -> tuple:
        pass