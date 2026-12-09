FROM apache/airflow:3.4.0

# Adicione aqui as dependências Python importadas pelos módulos em src/app_mlops.
COPY airflow/requirements.txt /requirements-airflow.txt

# Mantém a versão do Airflow da imagem e respeita as constraints da distribuição.
RUN pip install --no-cache-dir \
    "apache-airflow==${AIRFLOW_VERSION}" \
    -r /requirements-airflow.txt \
    --constraint "${HOME}/constraints.txt"
