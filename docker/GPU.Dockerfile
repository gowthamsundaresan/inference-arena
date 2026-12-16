FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel
RUN python -m pip install --no-cache-dir cupy-cuda12x==13.6.0
COPY inference_arena /opt/arena/inference_arena
RUN python -c "import site,pathlib; (pathlib.Path(site.getsitepackages()[0])/'arena.pth').write_text('/opt/arena\n')"
WORKDIR /app
