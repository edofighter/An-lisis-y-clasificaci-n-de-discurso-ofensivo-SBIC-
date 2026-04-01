import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class BiasPredictor:
    def __init__(self, model_path="./models/final_model"):
        # Carga el modelo y el tokenizer guardados tras el entrenamiento.
       self.tokenizer = AutoTokenizer.from_pretrained(model_path)
       self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
       self.classes = ["Safe (Inocuo)", "Questionable (Dudoso)", "Offensive (Ofensivo)"] 

    def predict(self, text):
        # Preparar el texto para el modelo
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
        
        # Inferencia
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Convertir la salida del modelo (logits) en probabilidades (0 a 1)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            # Elegir la clase con mayor probabilidad
            target_class = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][target_class].item()
        return self.classes[target_class], confidence        

if __name__ == "__main__":
    # Ejemplo de prueba rápida para verificar que el modelo funciona correctamente.
    predictor = BiasPredictor()
    text = "Everyone should have the same opportunities regardless of their background."
    label, score = predictor.predict(text)
    print(f"\n--- Prueba de Inferencia ---")
    print(f"Texto: {text}")
    print(f"Predicción: {label} ({score:.2%})")