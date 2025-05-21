FROM python:3.13-slim

WORKDIR /app

# Install uv
RUN pip install uv

# Copy application code
COPY .streamlit .streamlit
COPY src src
COPY pyproject.toml pyproject.toml
# Copy application data
COPY data /app/data

# Install dependencies using uv
RUN uv venv -p 3.13
RUN uv pip install -e .

# Expose the Streamlit port
EXPOSE 8080

# Ensure streamlit app is healthy
HEALTHCHECK CMD curl --fail http://localhost:8080/_stcore/health

# Run the streamlit app
SHELL ["/bin/bash", "-c"]
ENTRYPOINT source .venv/bin/activate && streamlit run src/app.py --server.port=8080 --server.address=0.0.0.0