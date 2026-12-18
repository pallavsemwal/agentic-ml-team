# Builds a model package from a folder holding predict.py and a pinned requirements.txt.
FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --disable-pip-version-check -r requirements.txt
COPY . .
RUN chmod -R a+rX /app \
    && printf '#!/bin/sh\nexec python /app/predict.py "$@"\n' > /usr/local/bin/predict \
    && chmod 755 /usr/local/bin/predict
CMD ["predict", "--help"]
