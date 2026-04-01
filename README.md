# Social Bias Inference - SBIC Classifier 🤖

Este repositorio contiene un pipeline profesional de NLP para detectar sesgos sociales y ofensas implícitas utilizando el dataset **OpenML ID 46992**.

## 🛠️ Arquitectura
- **Modelo:** DistilRoBERTa-base (Fine-tuning).
- **Datos:** SBIC (Social Bias Inference Corpus) vía OpenML API.
- **Entorno:** VS Code / Jupyter (aceleracion por GPU opcional).

## 📁 Estructura
- `src/data_loader.py`: Ingesta automática desde OpenML.
- `src/train.py`: Script de entrenamiento con Trainer API de Hugging Face.
- `src/inference.py`: Clase para realizar predicciones con el modelo entrenado.

## 🚀 Cómo usar
1. Clonar el repositorio.
2. Instalar dependencias: `pip install -r requirements.txt`.
3. Ejecutar el entrenamiento: `python src/train.py`.