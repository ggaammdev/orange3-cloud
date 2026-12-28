# The usage statistics' collector. collector/setup.sh builds and deploys it.
#
# Build (from the repository root):
#   docker buildx build -f collector/Dockerfile --platform linux/amd64 -t usage-collector .

FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

# Pinned by digest, so Dependabot proposes each new Debian base image.
FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979 AS build

COPY --from=uv /uv /usr/local/bin/
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_NO_CACHE=1 UV_NO_PROGRESS=1 UV_LINK_MODE=copy
COPY collector/requirements.txt /
RUN uv venv --python 3.13 --managed-python /opt/venv \
    && uv pip install --python /opt/venv --require-hashes --compile-bytecode -r /requirements.txt

FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979

RUN useradd --uid 1000 collector
COPY --from=build /opt/python /opt/python
COPY --from=build /opt/venv /opt/venv
COPY collector/app.py collector/bigquery.py /app/collector/
# The message models, which the add-on uses too.
COPY orangecontrib/cloud/protocol/usage.py /app/orangecontrib/cloud/protocol/

USER collector
WORKDIR /app
ENV PATH=/opt/venv/bin:/usr/bin:/bin PYTHONUNBUFFERED=1
EXPOSE 8080

# No access log, and no reading of the headers with the sender's address.
CMD ["uvicorn", "--factory", "collector.app:production_app", "--host", "0.0.0.0", "--port", "8080", \
     "--no-access-log", "--no-proxy-headers", "--log-level", "warning"]
