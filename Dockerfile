FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN useradd -m -u 1000 user
COPY requirements.txt requirements-app.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt
COPY --chown=user:user src ./src
COPY --chown=user:user workbench ./workbench
COPY --chown=user:user web ./web
RUN chown user:user /app
USER user
# Build the real ensemble from SEG benchmark; no placeholder model.
RUN python -m workbench.train --threads 4
EXPOSE 7860
CMD ["uvicorn","workbench.api:app","--host","0.0.0.0","--port","7860"]
