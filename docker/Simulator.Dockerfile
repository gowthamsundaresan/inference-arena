FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
COPY blis /usr/local/bin/blis
ENV ARENA_BLIS=/usr/local/bin/blis
COPY inference_arena /usr/local/lib/python3.13/site-packages/inference_arena
RUN python -I -c "from inference_arena.simulation.blis import binary; binary()"
WORKDIR /app
