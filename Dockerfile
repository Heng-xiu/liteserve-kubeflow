# ARG PYTHON_VERSION=3.12
# FROM python:$PYTHON_VERSION-slim

FROM pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

WORKDIR /app
COPY . /app

# Install litserve and requirements
RUN pip install --no-cache-dir litserve==0.2.7 -r requirements.txt
EXPOSE 8080
CMD ["python", "/app/surgery_api.py", "--port", "8080"]