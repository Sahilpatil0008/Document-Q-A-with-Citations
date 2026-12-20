# Hugging Face Spaces (Docker SDK) / any container host
FROM python:3.12-slim

# HF Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Download the embedding model at build time so the first visitor doesn't wait
RUN python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2 as M; M(preferred_providers=['CPUExecutionProvider'])(['warm up'])"

COPY --chown=user . .

EXPOSE 7860
# XSRF/CORS off: Spaces show the app inside an iframe, where file uploads otherwise fail with 403
CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", "--server.port=7860", \
     "--server.headless=true", "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
