# Build from the repository root with -f evals/grader.Dockerfile.
FROM rust:1.100.0-bookworm AS rust
FROM node:26.13.1-bookworm
COPY --from=rust /usr/local/cargo /usr/local/cargo
COPY --from=rust /usr/local/rustup /usr/local/rustup
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PLAYWRIGHT_BROWSERS_PATH=/opt/browsers
ENV PATH=/opt/node_modules/.bin:/usr/local/cargo/bin:${PATH}
WORKDIR /opt
ARG TARGETARCH
COPY SAKAE_LOCK.json evals/benchmark_spec.json evals/grader_manifest.cjs ./
RUN node grader_manifest.cjs SAKAE_LOCK.json benchmark_spec.json > package.json && \
    node grader_manifest.cjs SAKAE_LOCK.json benchmark_spec.json --workspace > pnpm-workspace.yaml && \
    case "$TARGETARCH" in amd64) arch=x64 ;; arm64) arch=arm64 ;; *) exit 1 ;; esac && \
    version="$(node -p 'require("./SAKAE_LOCK.json").local_toolchains.pnpm')" && \
    curl -fsSL "https://github.com/pnpm/pnpm/releases/download/v${version}/pnpm-linux-${arch}" -o /usr/local/bin/pnpm && \
    chmod 755 /usr/local/bin/pnpm && test "$(pnpm --version)" = "$version" && \
    pnpm install && node grader_manifest.cjs SAKAE_LOCK.json benchmark_spec.json /opt/node_modules && \
    pnpm exec playwright-core install --with-deps chromium
WORKDIR /opt/jobs/case
