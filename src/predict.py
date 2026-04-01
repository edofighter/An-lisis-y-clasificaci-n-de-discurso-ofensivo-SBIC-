import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Función de predicción independiente para uso rápido sin necesidad de instanciar una clase.
def predict_bias(text):
    model_path = "./models/final_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    # Preparar el texto para el modelo
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    
    # Inferencia
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).item()
        # Mapear la predicción a la clase correspondiente
        classes = ["Safe (Inocuo)", "Questionable (Dudoso)", "Offensive (Ofensivo)"]
    return classes[pred], probs[0][pred].item()

# Prueba rápida para verificar que el modelo funciona correctamente.
if __name__ == "__main__":
    sample_text = "I think some people are just less qualified for this job."
    result, score = predict_bias(sample_text)
    print(f"Texto: {sample_text}")
    print(f"Resultado: {result} ({score:.2%})")