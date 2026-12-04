FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY demandcast ./demandcast
COPY dashboard ./dashboard
COPY scripts ./scripts
COPY artifacts ./artifacts
ENV PYTHONPATH=/app DEMANDCAST_ARTIFACTS=/app/artifacts
EXPOSE 8000 8501
CMD ["uvicorn", "demandcast.api:app", "--host", "0.0.0.0", "--port", "8000"]
