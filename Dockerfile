FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY inferflow ./inferflow
RUN useradd --uid 10001 --no-create-home inferflow
USER 10001
EXPOSE 8000
# Same image runs either service; pick with SERVICE=gateway|worker
CMD ["sh", "-c", "exec uvicorn --factory inferflow.${SERVICE:-gateway}.app:app_factory --host 0.0.0.0 --port ${PORT:-8000}"]
