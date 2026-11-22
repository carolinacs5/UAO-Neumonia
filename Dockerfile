FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    NEUMONIA_DEMO=true

WORKDIR /home/src

COPY requirements-core.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY . .

# La inferencia real requiere adicionalmente: pip install -r requirements.txt
# y el binario WilhemNet86.h5 (no incluido en el repositorio).
CMD ["python", "detector_neumonia.py", "--smoke"]
