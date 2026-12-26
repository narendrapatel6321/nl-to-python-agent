FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

RUN pip install --no-cache-dir \
    pandas \
    numpy \
    scipy \
    matplotlib \
    pyarrow

USER 65534:65534
WORKDIR /output
