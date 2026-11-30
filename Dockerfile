FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

ENV PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1
WORKDIR /app

COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .
# El modelo Model/conv_MLP_84.h5 NO va en la imagen: monte un volumen en /app/Model.
EXPOSE 8501
CMD ["uv", "run", "streamlit", "run", "src/ui.py", "--server.address=0.0.0.0"]
