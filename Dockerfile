# Phaser (IROS 2025): calibration and steering software on the authors' example data, CPU only, headless.
# The example images (2.6 GB) are not copied into the image: mount the repository at /repo.
#
# Build:  docker build -t phaser:demo .
# Run:    docker run --rm -v "$PWD":/repo:ro phaser:demo --quick         (shipped 2D points only, no images, < 1 min)
#         docker run --rm -v "$PWD":/repo:ro phaser:demo                 (all stages, about 12 min on 2 cores; ends with
#         RESULT: FAIL because of check C4, which is the known result, see docker/README_docker.md)
# Keep the outputs:  add  -v <out>:/out -e PHASER_OUT=/out --user "$(id -u):$(id -g)"
FROM python:3.8-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Versions of track_steer/phaser_env.yml; headless OpenCV instead of the GUI build.
# sympy (geometry.py), pandas and pyserial (lib/mirror.py) are imported but missing in phaser_env.yml.
RUN pip install --no-cache-dir --retries 10 --timeout 60 \
    numpy==1.24.4 scipy==1.10.1 matplotlib==3.7.5 opencv-python-headless==4.10.0.84 scikit-spatial==8.0.0 \
    sympy==1.13.3 pandas==2.0.3 pyserial==3.5

COPY docker/ /demo/
RUN useradd --create-home demo
USER demo
ENV MPLCONFIGDIR=/tmp/mpl MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PHASER_REPO=/repo
ENTRYPOINT ["python", "/demo/run_demo.py"]
CMD []
