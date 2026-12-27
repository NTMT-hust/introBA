FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 1000 analyst
WORKDIR /app
COPY ["src/Module 6/requirements.txt", "./"]
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY --chown=analyst:analyst output/Models /app/output/Models
COPY --chown=analyst:analyst output/Features/feature_scaling_parameters.csv /app/output/Features/feature_scaling_parameters.csv
COPY --chown=analyst:analyst output/Deployment /app/output/Deployment
COPY --chown=analyst:analyst ["src/Module 6", "/app/src/module6"]
WORKDIR /app/src/module6
USER analyst
EXPOSE 7860
CMD ["sh", "-c", "python -m uvicorn api:app --host 0.0.0.0 --port ${PORT:-7860}"]
