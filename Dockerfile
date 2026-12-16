# Base images and build tooling are pinned to exact versions (NCA-EV-005).
# Tag + digest: bump both together (Renovate/Dependabot can track the digests).
FROM python:3.13.18-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS build

ENV PYTHONUNBUFFERED=1

# Install uv (pinned, never :latest)
COPY --from=ghcr.io/astral-sh/uv:0.13.16@sha256:492bbd8e3e2c99944a4c1d7b27710e89394d969552b744997797029223094c09 /uv /uvx /bin/

WORKDIR /app

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Create virtual environment and install dependencies with uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy
RUN uv sync --frozen --no-install-project --no-dev

# Final stage
FROM python:3.13.18-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ENV PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

# Copy virtual environment from build stage
COPY --from=build /opt/venv /opt/venv

# Run as an unprivileged user; /app must stay writable for .temp/ and .results/.
RUN useradd --create-home --uid 10001 runner \
    && mkdir -p /app \
    && chown runner:runner /app
WORKDIR /app

# Copy application code
COPY --chown=runner:runner . .

USER runner

CMD ["python", "-u", "/app/run.py"]
