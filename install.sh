#!/bin/bash
###############################################################################
#  Standalize Knowledge Platform - One-Click Installer
#  Target: Ubuntu 22.04 LTS or compatible Linux server
#  Usage: chmod +x install.sh && sudo ./install.sh
###############################################################################

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

log()  { echo -e "${GREEN}[OK]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
err()  { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }
info() { echo -e "${BLUE}[INFO]${NC} $1"; }

PROJECT_NAME="standalize-knowledge"
PROJECT_DIR="/opt/${PROJECT_NAME}"
VENV_DIR="${PROJECT_DIR}/venv"
SERVICE_NAME="standalize-knowledge"
WEB_PORT=8266
PYTHON_VERSION="python3.10"
RUN_USER="standalize-knowledge"
LOG_FILE="standalize-knowledge.log"
ERROR_LOG_FILE="standalize-knowledge-error.log"

echo ""
echo -e "${BLUE}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║      Standalize Knowledge Platform - Installer v1.0        ║${NC}"
echo -e "${BLUE}║       Public-ready document intelligence deployment        ║${NC}"
echo -e "${BLUE}╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""

if [[ $EUID -ne 0 ]]; then
    err "This script must run with sudo or as root. Example: sudo ./install.sh"
fi

info "Step 1/8: Updating system packages..."
apt-get update -qq
apt-get upgrade -y -qq
log "System packages updated"

info "Step 2/8: Installing system dependencies..."
apt-get install -y -qq \
    ${PYTHON_VERSION} \
    ${PYTHON_VERSION}-venv \
    ${PYTHON_VERSION}-dev \
    python3-pip \
    build-essential \
    libmagic1 \
    poppler-utils \
    libreoffice-writer \
    curl \
    wget \
    ufw \
    git \
    jq \
    > /dev/null 2>&1
log "System dependencies installed"

info "Step 3/8: Creating service user..."
if ! id "${RUN_USER}" &>/dev/null; then
    useradd -r -s /bin/false -m -d /home/${RUN_USER} ${RUN_USER}
    log "Service user '${RUN_USER}' created"
else
    log "Service user '${RUN_USER}' already exists"
fi

info "Step 4/8: Creating project structure..."
mkdir -p ${PROJECT_DIR}/{src/{core,processors,pipeline,output},config/prompts,input,output,templates,static,logs,data}

if [ ! -f "${PROJECT_DIR}/src/main.py" ]; then
    warn "Application files were not found in ${PROJECT_DIR}/src/"
    warn "Attempting to copy the local project into the deployment directory."

    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

    if [ -f "${SCRIPT_DIR}/src/main.py" ]; then
        info "Copying project files from ${SCRIPT_DIR}..."
        cp -r "${SCRIPT_DIR}/src/"* "${PROJECT_DIR}/src/"
        cp -r "${SCRIPT_DIR}/config/"* "${PROJECT_DIR}/config/"
        cp -r "${SCRIPT_DIR}/templates/"* "${PROJECT_DIR}/templates/" 2>/dev/null || true
        cp -r "${SCRIPT_DIR}/static/"* "${PROJECT_DIR}/static/" 2>/dev/null || true
        [ -f "${SCRIPT_DIR}/requirements.txt" ] && cp "${SCRIPT_DIR}/requirements.txt" "${PROJECT_DIR}/"
        [ -f "${SCRIPT_DIR}/.env.example" ] && cp "${SCRIPT_DIR}/.env.example" "${PROJECT_DIR}/"
        [ -f "${SCRIPT_DIR}/input/config.inp" ] && cp "${SCRIPT_DIR}/input/config.inp" "${PROJECT_DIR}/input/"
        log "Project files copied"
    else
        err "Source files were not found. Run install.sh from the project directory or copy the project into ${PROJECT_DIR} first."
    fi
fi

touch ${PROJECT_DIR}/src/__init__.py
touch ${PROJECT_DIR}/src/core/__init__.py
touch ${PROJECT_DIR}/src/processors/__init__.py
touch ${PROJECT_DIR}/src/pipeline/__init__.py
touch ${PROJECT_DIR}/src/output/__init__.py
log "Project structure created"

info "Step 5/8: Creating the Python virtual environment..."
${PYTHON_VERSION} -m venv ${VENV_DIR}
source ${VENV_DIR}/bin/activate
pip install --upgrade pip setuptools wheel -q

if [ -f "${PROJECT_DIR}/requirements.txt" ]; then
    pip install -r ${PROJECT_DIR}/requirements.txt -q
    log "Python dependencies installed"
else
    err "requirements.txt was not found at ${PROJECT_DIR}/requirements.txt"
fi

deactivate

info "Step 6/8: Preparing environment variables..."
ENV_FILE="${PROJECT_DIR}/.env"
if [ ! -f "${ENV_FILE}" ]; then
    if [ -f "${PROJECT_DIR}/.env.example" ]; then
        cp "${PROJECT_DIR}/.env.example" "${ENV_FILE}"
    else
        cat > "${ENV_FILE}" <<'ENVEOF'
# Standalize Knowledge Platform environment variables
GEMINI_API_KEY=YOUR_GEMINI_API_KEY_HERE
WEB_HOST=0.0.0.0
WEB_PORT=8266
WEB_DEBUG=false
LOG_LEVEL=INFO
WEB_SECRET_KEY=change-this-secret
ENVEOF
    fi
    warn "Created ${ENV_FILE}. Update it with your deployment secrets before starting the service."
else
    log "Environment file already exists"
fi

info "Step 7/8: Configuring systemd service..."
chown -R ${RUN_USER}:${RUN_USER} ${PROJECT_DIR}
chmod -R 755 ${PROJECT_DIR}
chmod 600 ${ENV_FILE}
chown ${RUN_USER}:${RUN_USER} ${ENV_FILE}

cat > /etc/systemd/system/${SERVICE_NAME}.service <<SVCEOF
[Unit]
Description=Standalize Knowledge Platform
After=network.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
Group=${RUN_USER}
WorkingDirectory=${PROJECT_DIR}
EnvironmentFile=${PROJECT_DIR}/.env
ExecStart=${VENV_DIR}/bin/python ${PROJECT_DIR}/src/web_app.py
Restart=always
RestartSec=5
StandardOutput=append:${PROJECT_DIR}/logs/${LOG_FILE}
StandardError=append:${PROJECT_DIR}/logs/${ERROR_LOG_FILE}
NoNewPrivileges=true
ProtectSystem=strict
ReadWritePaths=${PROJECT_DIR}
PrivateTmp=true
LimitNOFILE=65535
MemoryMax=6G
CPUQuota=180%

[Install]
WantedBy=multi-user.target
SVCEOF

cat > /etc/logrotate.d/${SERVICE_NAME} <<LOGEOF
${PROJECT_DIR}/logs/*.log {
    daily
    missingok
    rotate 14
    compress
    delaycompress
    notifempty
    create 0640 ${RUN_USER} ${RUN_USER}
    sharedscripts
    postrotate
        systemctl reload ${SERVICE_NAME} > /dev/null 2>&1 || true
    endscript
}
LOGEOF

systemctl daemon-reload
systemctl enable ${SERVICE_NAME}
log "Systemd service configured"

info "Step 8/8: Configuring the firewall..."
ufw allow ${WEB_PORT}/tcp comment "Standalize Knowledge Platform" > /dev/null 2>&1 || true
ufw allow 22/tcp comment "SSH" > /dev/null 2>&1 || true

if ! ufw status | grep -q "Status: active"; then
    warn "UFW is not active. Enable it manually with: sudo ufw enable"
else
    log "Firewall rule added for port ${WEB_PORT}"
fi

echo ""
echo -e "${GREEN}╔══════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║                Installation completed successfully          ║${NC}"
echo -e "${GREEN}╠══════════════════════════════════════════════════════════════╣${NC}"
echo -e "${GREEN}║  Project directory: ${PROJECT_DIR}${NC}"
echo -e "${GREEN}║  Web UI: http://<YOUR_SERVER_IP>:${WEB_PORT}${NC}"
echo -e "${GREEN}║                                                              ${NC}"
echo -e "${GREEN}║  Next steps                                                  ${NC}"
echo -e "${GREEN}║  1. Edit the environment file:                               ${NC}"
echo -e "${GREEN}║     sudo nano ${PROJECT_DIR}/.env${NC}"
echo -e "${GREEN}║  2. Start the service:                                       ${NC}"
echo -e "${GREEN}║     sudo systemctl start ${SERVICE_NAME}${NC}"
echo -e "${GREEN}║  3. Check service health:                                    ${NC}"
echo -e "${GREEN}║     sudo systemctl status ${SERVICE_NAME}${NC}"
echo -e "${GREEN}║  4. Follow application logs:                                 ${NC}"
echo -e "${GREEN}║     tail -f ${PROJECT_DIR}/logs/${LOG_FILE}${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""
