# ============================================================
# DOCKERFILE — Package Everything Into One Container
# ============================================================
# WHAT IS THIS FILE?
#   Instructions for Docker to build a container.
#   Like a recipe: "start with Python, add my code, install
#   libraries, then run the API."
#
# HOW TO BUILD AND RUN (when Docker is installed):
#   docker build -t fraud-detection-api .
#   docker run -p 8000:8000 fraud-detection-api
#   Then open: http://127.0.0.1:8000/docs
# ============================================================

FROM python:3.14-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY models/ ./models/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

