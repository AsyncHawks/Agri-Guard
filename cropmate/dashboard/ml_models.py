import os
import joblib
import numpy as np
import traceback

# Don't import TensorFlow at module level to avoid compatibility issues
# It will be imported lazily when needed

class CropRecommender:
    def __init__(self):
        self.model = None
        self.load_model()

    def load_model(self):
        try:
            # Construct path to the model file
            # Assuming this file is in cropmate/dashboard/
            # and model is in cropmate/dashboard/models/RF.pkl
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_dir, 'models', 'RF.pkl')
            self.model = joblib.load(model_path)
            print(f"Model loaded from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None

    def predict(self, n, p, k, temp, humidity, ph, rainfall):
        if not self.model:
            return "Model not loaded"
        
        try:
            # Prepare input data
            # Model likely expects a 2D array
            input_data = np.array([[n, p, k, temp, humidity, ph, rainfall]])
            prediction = self.model.predict(input_data)
            return prediction[0]
        except Exception as e:
            return f"Prediction error: {str(e)}"

class PlantDiseaseDetector:
    def __init__(self):
        self.model = None
        # Common 38 classes for PlantVillage dataset
        self.class_names = [
            'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
            'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 
            'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 
            'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 
            'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 
            'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 
            'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 
            'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 'Raspberry___healthy', 
            'Soybean___healthy', 'Squash___Powdery_mildew', 'Strawberry___Leaf_scorch', 
            'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight', 
            'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 
            'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 
            'Tomato___healthy'
        ]
        self.load_model()

    def load_model(self):
        try:
            # Lazy import TensorFlow only when needed
            import tensorflow as tf
            from tensorflow.keras.models import load_model
            
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_dir, 'models', 'trained_plant_disease_model.h5')
            if os.path.exists(model_path):
                self.model = load_model(model_path)
                print(f"Disease detection model loaded from {model_path}")
            else:
                print(f"Model file not found at {model_path}")
        except ImportError:
            print("Warning: TensorFlow not found. Disease detection will be disabled.")
            self.model = None
        except Exception as e:
            print(f"Error loading disease model: {e}")
            traceback.print_exc()
            self.model = None

    def predict_image(self, image_file):
        if not self.model:
            return {
                "error": "Model not loaded. TensorFlow may not be installed or model file is missing."
            }
            
        try:
            # Lazy import PIL and TensorFlow utilities
            from PIL import Image
            from tensorflow.keras.preprocessing.image import img_to_array
            
            # Open image using PIL
            img = Image.open(image_file)
            if img.mode != "RGB":
                img = img.convert("RGB")
            img = img.resize((128, 128))  # Match training size
            
            # Preprocess - NO normalization, model expects [0, 255]
            img_array = img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            
            predictions = self.model.predict(img_array)
            predicted_index = np.argmax(predictions[0])
            confidence = float(np.max(predictions[0]))
            
            if predicted_index < len(self.class_names):
                result_label = self.class_names[predicted_index]
            else:
                result_label = f"Unknown Class {predicted_index}"
            
            # Formatting the output
            parts = result_label.split("___")
            plant_name = parts[0].replace("_", " ") if len(parts) > 0 else "Unknown Plant"
            disease_name = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown Condition"
            
            return {
                "plant": plant_name,
                "disease": disease_name,
                "original_label": result_label,
                "confidence": confidence
            }
            
        except Exception as e:
            traceback.print_exc()
            return {"error": f"Error parsing image: {str(e)}"}

crop_recommender = CropRecommender()
plant_disease_detector = PlantDiseaseDetector()
