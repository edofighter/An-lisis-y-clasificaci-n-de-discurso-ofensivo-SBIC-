import sys
from train import train_model
from inference import BiasPredictor

def main(): 
    if len(sys.argv) < 2:
        print("Usage: python main.py [train|inference]")
        return  
    
    mode = sys.argv[1]
    
    if mode == "train":
        train_model()
    elif mode == "inference":
        text = sys.argv[2] if len(sys.argv) > 2 else "Hello world"
        predictor = BiasPredictor()
        label, conf = predictor.predict(text)
        print(f"Resultado: {label} (Confianza: {conf:.2f})")

if __name__ == "__main__":
    main()