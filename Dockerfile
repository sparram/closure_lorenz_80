FROM python:3.11.16-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

RUN mkdir -p data media && \
    python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/sparram/closure_lorenz_80/releases/download/v2.0.0/NN_training_data.mat', 'data/NN_training_data.mat')"

COPY . .

CMD ["python", "-m", "val.plot_sim"]