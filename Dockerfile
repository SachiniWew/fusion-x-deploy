FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

WORKDIR /code

# System deps
RUN apt-get update && apt-get install -y \
    gcc g++ make curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /code/
RUN pip install --no-cache-dir -r requirements.txt

COPY . /code/

# Auto-download models & prep COCO captions at build (HF cache handles)
RUN python download_models.py || true
RUN python prepare_coco.py || true  # Creates data/coco_captions.json if data/annotations exist (optional)

# Ensure dirs
RUN mkdir -p models results data/coco static/css static/js templates

EXPOSE 7860

ENV FLASK_APP=app.py
ENV PORT=7860

CMD ["python", "app.py"]
