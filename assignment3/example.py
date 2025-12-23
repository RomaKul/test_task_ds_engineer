import numpy as np
from digit_classifier import DigitClassifier

# Create a sample 28x28x1 image
image = np.random.randn(28, 28, 1)

# Initialize classifier with different algorithms
classifier_cnn = DigitClassifier(algorithm='cnn')
classifier_rf = DigitClassifier(algorithm='rf')
classifier_rand = DigitClassifier(algorithm='rand')

# Make predictions (all use the same interface)
pred_cnn = classifier_cnn.predict(image)
pred_rf = classifier_rf.predict(image)
pred_rand = classifier_rand.predict(image)

print(f"CNN prediction: {pred_cnn}")
print(f"Random Forest prediction: {pred_rf}")
print(f"Random model prediction: {pred_rand}")

# Get model information
info = classifier_cnn.get_model_info()
print(f"Model info: {info}")