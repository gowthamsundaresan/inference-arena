FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
COPY inference_arena /usr/local/lib/python3.13/site-packages/inference_arena
COPY inputs /opt/inputs
ENV ARENA_INPUTS=/opt/inputs
RUN python -I -m inference_arena.frontier.cli fetch
WORKDIR /app
