"""DAG do Apache Airflow para executar o pipeline de dados do DataPulse."""

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator


# No computador local, a raiz é inferida a partir de:
# DATAPULSE/airflow/dag/datapulse_pipeline.py
# Em Docker, defina DATAPULSE_PROJECT_ROOT para o caminho onde o projeto
# completo foi montado dentro do container.
PROJECT_ROOT = Path(
    os.getenv("DATAPULSE_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
).resolve()

SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "industrial_data_raw.csv"
SILVER_PATH = PROJECT_ROOT / "data" / "silver" / "industrial_data_silver.csv"
SERVING_PATH = PROJECT_ROOT / "data" / "serving" / "industrial_data_serving.csv"


def generate_raw_data() -> None:
    """Gera os dados brutos e salva o CSV na camada raw."""
    import app_mlops.data.gerate_data as gd

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    gd.gerate_data(str(RAW_PATH))


def preprocess_and_save_silver() -> None:
    """Carrega os dados raw, aplica o pré-processamento e salva na camada silver."""
    import app_mlops.data.load_data as ld
    import app_mlops.data.preprocess_data as ppd

    df = ld.load_data(str(RAW_PATH))
    df = ppd.main(df)

    SILVER_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SILVER_PATH, index=False)


def build_features_and_save_serving() -> None:
    """Carrega os dados silver, constrói features e salva na camada serving."""
    import app_mlops.data.load_data as ld
    import app_mlops.features.build_features as bf

    df = ld.load_data(str(SILVER_PATH))
    df = bf.main(df)

    SERVING_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SERVING_PATH, index=False)


DEFAULT_ARGS = {
    "owner": "datapulse",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


with DAG(
    dag_id="datapulse_pipeline",
    description="Geração, pré-processamento e engenharia de features do DataPulse",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2024, 1, 1),
    schedule=None,  # Execução manual; altere para "@daily" se desejar agendamento.
    catchup=False,
    max_active_runs=1,
    tags=["datapulse", "data-engineering", "mlops"],
) as dag:
    generate_raw = PythonOperator(
        task_id="generate_raw_data",
        python_callable=generate_raw_data,
    )

    preprocess = PythonOperator(
        task_id="preprocess_and_save_silver",
        python_callable=preprocess_and_save_silver,
    )

    build_features = PythonOperator(
        task_id="build_features_and_save_serving",
        python_callable=build_features_and_save_serving,
    )

    # Ordem de execução: raw -> silver -> serving
    generate_raw >> preprocess >> build_features
