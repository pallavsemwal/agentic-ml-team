# Builds a model package from a folder holding predict.py and a pinned requirements.txt.
# BASE already has the requirements installed. Built without a network; see packages.py.
ARG BASE
FROM $BASE
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
WORKDIR /app
COPY . .
# Full paths, because a requirement can install commands that hide the usual ones.
RUN /bin/chmod -R a+rX /app \
    && printf '#!/bin/sh\nexec python /app/predict.py "$@"\n' > /usr/local/bin/predict \
    && /bin/chmod 755 /usr/local/bin/predict
CMD ["predict", "--help"]
