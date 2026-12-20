# Installs wheels that a sandbox collected. Built without a network; see packages.py.
ARG BASE
FROM $BASE
# Only wheels: installing one copies files and runs none of its code.
RUN --mount=type=bind,target=/wheels \
    set -- /wheels/*.whl; \
    if [ -e "$1" ]; then \
        python -m pip install --no-index --no-deps --no-cache-dir \
            --disable-pip-version-check --root-user-action=ignore "$@"; \
    fi
