import logging
import os
from datetime import datetime
import glob
import json
import pandas as pd
from sklearn.pipeline import Pipeline

import dill


# Вычисление пути к корневой папке проекта
current_dir = os.getcwd()  # C:\Users\User\airflow_hw\modules
parent_dir = os.path.dirname(current_dir)  # C:\Users\User\airflow_hw
path = os.environ.get('PROJECT_PATH', parent_dir)


def load_model() -> Pipeline:
    """Загружает последнюю обученную модель из папки data/models."""
    models_dir = os.path.join(path, 'data', 'models')
    model_files = glob.glob(os.path.join(models_dir, '*.pkl'))
    latest_model_file = max(model_files, key=os.path.getctime)
    with open(latest_model_file, 'rb') as file:
        model = dill.load(file)
    logging.info(f"Loaded model from {latest_model_file}")
    return model

def make_pred(model):
    # датафрейм с предсказаниями
    df_pred = pd.DataFrame(columns=['id', 'prediction'])
    for i in os.listdir(f'{path}/data/test'):
        id = int(i.split('.')[0])
        with open(f'{path}/data/test/{id}.json') as fin:
            form = json.load(fin)
            df = pd.DataFrame.from_dict([form])
            y = model.predict(df)
            results = pd.DataFrame({'id': [id], 'prediction': [y]})
            df_pred = pd.concat([df_pred, results], ignore_index=True)

    return df_pred

def save_predictions(df: pd.DataFrame) -> None:
    """Сохраняет предсказания в CSV в папке data/predictions."""
    predictions_dir = os.path.join(path, 'data', 'predictions')

    timestamp = datetime.now().strftime("%Y%m%d%H%M")
    file_name = f'predictions_{timestamp}.csv'
    file_path = os.path.join(predictions_dir, file_name)
    df.to_csv(file_path, index=False)


def predict() -> None:
    """Основная функция для предсказаний."""
    model = load_model()
    df_pred = make_pred(model)
    save_predictions(df_pred)

if __name__ == '__main__':
    predict()