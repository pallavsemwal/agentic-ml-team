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
# LightGBM needs the system's OpenMP library, which the base image lacks. scikit-learn's wheel brings
# a copy under another name, so link to that one. Both then share it.
RUN for lib in /usr/local/lib/python3*/site-packages/scikit_learn.libs/libgomp-*.so*; do \
        if [ -e "$lib" ] && [ ! -e /usr/lib/libgomp.so.1 ]; then \
            /bin/ln -s "$lib" /usr/lib/libgomp.so.1; \
        fi; \
    done
