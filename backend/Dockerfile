FROM python:3.13-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    git \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir tabulate thop \
    && pip install --no-cache-dir --no-deps --no-build-isolation git+https://github.com/Megvii-BaseDetection/YOLOX.git \
    && pip uninstall -y polars-runtime-32 || true \
    && pip install --no-cache-dir "polars[rtcompat]==2.1.0"

COPY app ./app
COPY create_admin.py ./

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
