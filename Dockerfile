# syntax=docker/dockerfile:1

FROM golang:1.27-alpine AS builder
WORKDIR /src

COPY go.mod go.sum* ./
RUN go mod download

COPY cmd/ ./cmd/
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -o /out/server ./cmd/server

FROM alpine:3.21 AS runtime
RUN apk add --no-cache ca-certificates && adduser -D -u 10001 appuser
WORKDIR /app

COPY --from=builder /out/server /app/server
# Requires artifacts/model.json to exist before `make docker-build`
# (or mount it at runtime with `-v "$(pwd)/artifacts/model.json:/app/artifacts/model.json:ro"`).
COPY artifacts/model.json /app/artifacts/model.json

ENV ADDR=:8080
ENV MODEL_PATH=/app/artifacts/model.json

USER appuser
EXPOSE 8080
ENTRYPOINT ["/app/server"]
