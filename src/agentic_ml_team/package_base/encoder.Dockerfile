# Builds an encoder package from a folder holding encode.py (contract v3). BASE is the neural base
# image, which has every library. Built without a network; see packages.py.
ARG BASE
FROM $BASE
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
WORKDIR /app
COPY . .
RUN /bin/chmod -R a+rX /app \
    && printf '#!/bin/sh\nexec python /app/encode.py "$@"\n' > /usr/local/bin/encode \
    && /bin/chmod 755 /usr/local/bin/encode
CMD ["encode", "--help"]
