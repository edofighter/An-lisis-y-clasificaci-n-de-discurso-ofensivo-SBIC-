import openml
import pandas as pd
from datasets import Dataset

def load_sbic_data(dataset_id=46992):
  #Descarga el dataset SBIC de OpenML y lo prepara para Hugging Face.
  print(f"Cargando dataset {dataset_id} desde OpenML...")
  dataset = openml.datasets.get_dataset(dataset_id) #
  
  
  # Obtener el dataframe del dataset
  df, _, _, _ = dataset.get_data(dataset_format="dataframe")
  
  # Limpieza de datos: eliminar filas con valores faltantes
  # Mapeo: 0.0 -> 0 (Safe), 0.5 -> 1 (Maybe), 1.0 -> 2 (Offensive)
  label_map= {0.0: 0, 0.5: 1, 1.0: 2}
  df['label'] = df['offensiveYN'].map(label_map).fillna(0).astype(int)
  print(f"Dataset cargado con {len(df)} ejemplos antes de limpieza.")
  
  #Asegurar que el texto sea string y sin espacios extra
  df['text'] = df['post'].astype(str).str.strip()
  print(f"Dataset cargado con {len(df)} ejemplos después de limpieza.")
  
  # Convertir a formato Dataset de Hugging Face
  hf_dataset = Dataset.from_pandas(df[['text', 'label']])
  print(f"Dataset cargado con {len(hf_dataset)} ejemplos.")
  
  # Split 80/20
  return hf_dataset.train_test_split(test_size=0.2, seed=42)

if __name__ == "__main__":
    # Prueba de carga del dataset
    data = load_sbic_data()
    print(f"Éxito: {len(data['train'])} ejemplos cargados.")
    