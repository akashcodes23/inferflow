FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
ARG INSTALL_WORKER_DEPS=false
COPY requirements.txt requirements-worker.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && if [ "$INSTALL_WORKER_DEPS" = "true" ]; then pip install --no-cache-dir -r requirements-worker.txt; fi
COPY inferflow ./inferflow
RUN useradd --uid 10001 --no-create-home inferflow
USER 10001
EXPOSE 8000
# Same image runs either service; pick with SERVICE=gateway|worker
CMD ["sh", "-c", "exec uvicorn --factory inferflow.${SERVICE:-gateway}.app:app_factory --host 0.0.0.0 --port ${PORT:-8000} --workers ${UVICORN_WORKERS:-1} --timeout-keep-alive 30"]
