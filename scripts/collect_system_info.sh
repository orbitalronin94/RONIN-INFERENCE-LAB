#!/usr/bin/env bash
set -euo pipefail
echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "runner_os=$(uname -a)"
echo "cpu_model=$(awk -F: '/model name/ {gsub(/^ +/, "", $2); print $2; exit}' /proc/cpuinfo || true)"
echo "logical_cpus=$(nproc)"
echo "cpu_flags=$(awk -F: '/flags/ {print $2; exit}' /proc/cpuinfo || true)"
echo "ram_mb=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)"
echo "disk=$(df -h . | tail -1)"
if command -v lscpu >/dev/null 2>&1; then lscpu; fi
if command -v free >/dev/null 2>&1; then free -h; fi
