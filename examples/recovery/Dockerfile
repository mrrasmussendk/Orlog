FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN pip install --no-cache-dir '.[postgres]' && mkdir /ledger && chown 10001:10001 /ledger
COPY examples/recovery/demo.py .
USER 10001:10001
CMD ["python", "-B", "demo.py"]
