import numpy as np
from typing import Union, Literal
from models import (
    DigitClassificationInterface,
    CNNModel,
    RandomForestModel,
    RandomModel
)


class DigitClassifier:
    
    def __init__(self, algorithm: Literal['cnn', 'rf', 'rand']):

        self.algorithm = algorithm
        self.model = self._initialize_model(algorithm)
        
    def _initialize_model(self, algorithm: str) -> DigitClassificationInterface:

        model_map = {
            'cnn': CNNModel,
            'rf': RandomForestModel,
            'rand': RandomModel
        }
        
        if algorithm not in model_map:
            raise ValueError(
                f"Unsupported algorithm: {algorithm}. "
                f"Supported algorithms: {list(model_map.keys())}"
            )
            
        return model_map[algorithm]()
    
    def predict(self, image: np.ndarray) -> int:

        if image.shape != (28, 28, 1):
            raise ValueError(
                f"Input image must have shape (28, 28, 1). "
                f"Got: {image.shape}"
            )
        
        if self.algorithm == 'cnn':
            processed_image = image
            
        elif self.algorithm == 'rf':
            processed_image = image.reshape(-1)
                
        elif self.algorithm == 'rand':
            # Random model expects 10x10 center crop
            # Calculate center crop coordinates
            h, w, _ = image.shape
            crop_h, crop_w = 10, 10
            start_h = (h - crop_h) // 2
            start_w = (w - crop_w) // 2
            processed_image = image[
                start_h:start_h + crop_h,
                start_w:start_w + crop_w,
                0  # Remove channel dimension
            ]
        
        # Make prediction
        return self.model.predict(processed_image)
    
    def get_algorithm(self) -> str:

        return self.algorithm
    
    def get_model_info(self) -> dict:

        return {
            'algorithm': self.algorithm,
            'input_shape': self.model.get_input_shape(),
            'model_type': type(self.model).__name__
        }