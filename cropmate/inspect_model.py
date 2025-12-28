import os
import traceback
import tensorflow as tf
from tensorflow.keras.models import load_model

try:
    model_path = '/Users/griffin/Desktop/nouman /CropMate/cropmate/dashboard/models/trained_plant_disease_model.keras'
    if not os.path.exists(model_path):
        print(f"File not found: {model_path}")
    else:
        model = load_model(model_path)
        print(f"Model loaded successfully.")
        print(f"Input Shape: {model.input_shape}")
        print(f"Output Shape: {model.output_shape}")
        
except Exception as e:
    print("An error occurred:")
    traceback.print_exc()
