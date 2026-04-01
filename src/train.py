import torch
import numpy as np
import evaluate
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer
)
from data_loader import load_sbic_data

def train_model():
    # Configuración de dispositivo
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Usando dispositivo: {device}")
    
    #   Cargar datos y Tokenizer
    model_ckpt = "distilroberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_ckpt)
    raw_data = load_sbic_data()
    
    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)
    tokenized_data = raw_data.map(tokenize_fn, batched=True)
    
    # Inicializar el Modelo (3 categorías de salida)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_ckpt, 
        num_labels=3
    ).to(device)
    
    # Métrica de Evaluación (F1-Macro)
    f1_metric = evaluate.load("f1")
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return f1_metric.compute(predictions=preds, references=labels, average="macro")
    
    # Hiperparametros de entrenamiento.
    # Compatibilidad con versiones de transformers donde
    # `evaluation_strategy` fue renombrado a `eval_strategy`.
    common_args = dict(
        output_dir="./models/bias-detector",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        logging_steps=100,
    )

    try:
        args = TrainingArguments(
            evaluation_strategy="epoch",
            **common_args,
        )
    except TypeError:
        args = TrainingArguments(
            eval_strategy="epoch",
            **common_args,
        )
    
    # Entrenador (Trainer API)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_data["train"],
        eval_dataset=tokenized_data["test"],
        compute_metrics=compute_metrics
    )
    print("Iniciando entrenamiento...")
    trainer.train()
    
    # Guardar modelo final
    model.save_pretrained("./models/final_model")
    tokenizer.save_pretrained("./models/final_model")
    print(" Modelo guardado en ./models/final_model")

if __name__ == "__main__":
    train_model()