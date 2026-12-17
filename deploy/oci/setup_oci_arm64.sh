#!/usr/bin/env bash
set -euo pipefail

# Provision Ubuntu 22.04/24.04 ARM64 VM on Oracle Cloud Always Free (Ampere A1)
# for the Chest X-ray Intelligence Platform backend ($0/month configuration).
#
# Prerequisites:
#   1. OCI VCN Security List allows inbound TCP 22, 80, 443.
#   2. deploy/oci/.env.oci exists (never commit real secrets to Git).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${SCRIPT_DIR}/.env.oci"

ARCH="$(uname -m)"
echo "[oci-setup] Detected architecture: ${ARCH}"
if [[ "${ARCH}" != "aarch64" && "${ARCH}" != "arm64" && "${ARCH}" != "x86_64" ]]; then
  echo "[oci-setup] ERROR: Unsupported CPU architecture: ${ARCH}" >&2
  exit 1
fi

MEM_MB="$(free -m | awk '/^Mem:/ {print $2}')"
echo "[oci-setup] Available RAM: ${MEM_MB} MB"
if (( MEM_MB < 1800 )); then
  echo "[oci-setup] ERROR: At least 2048 MB RAM is recommended for dual DenseNet-121 + Swin-Tiny." >&2
  exit 1
fi

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "[oci-setup] ERROR: Missing ${ENV_FILE}. Create it with DATABASE_URL, JWT_SECRET_KEY, SUPABASE_*, CHECKPOINT_*, CORS_ORIGINS, and API_DOMAIN." >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "[oci-setup] Installing Docker Engine & Compose plugin..."
  sudo apt-get update
  sudo apt-get install -y ca-certificates curl gnupg lsb-release
  sudo install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
  sudo chmod a+r /etc/apt/keyrings/docker.gpg
  echo \
    "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
    $(. /etc/os-release && echo "${VERSION_CODENAME}") stable" | \
    sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
  sudo usermod -aG docker "${USER}" || true
fi

echo "[oci-setup] Opening HTTP (80) and HTTPS (443) in OS firewall..."
if command -v ufw >/dev/null 2>&1 && sudo ufw status | grep -q "Status: active"; then
  sudo ufw allow OpenSSH
  sudo ufw allow 80/tcp
  sudo ufw allow 443/tcp
fi

# Oracle Ubuntu images include default REJECT rules in iptables/netfilter-persistent.
if sudo iptables -L INPUT -n | grep -q "REJECT"; then
  sudo iptables -C INPUT -p tcp -m state --state NEW -m tcp --dport 80 -j ACCEPT 2>/dev/null || \
    sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
  sudo iptables -C INPUT -p tcp -m state --state NEW -m tcp --dport 443 -j ACCEPT 2>/dev/null || \
    sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
  if command -v netfilter-persistent >/dev/null 2>&1; then
    sudo netfilter-persistent save
  fi
fi

echo "[oci-setup] Building and starting backend + Caddy HTTPS proxy..."
cd "${REPO_ROOT}"
sudo docker compose --env-file "${ENV_FILE}" -f deploy/oci/docker-compose.oci.yml up -d --build

echo "[oci-setup] Verifying internal readiness (up to 180s for checkpoint download + migrations)..."
for _ in $(seq 1 36); do
  if sudo docker compose --env-file "${ENV_FILE}" -f deploy/oci/docker-compose.oci.yml exec -T backend \
    python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:7860/api/v1/health/ready', timeout=5).read().decode())"; then
    echo "[oci-setup] Backend readiness verified!"
    exit 0
  fi
  sleep 5
done

echo "[oci-setup] ERROR: Backend readiness check timed out. Inspect logs with: sudo docker compose -f deploy/oci/docker-compose.oci.yml logs -f backend" >&2
exit 1
