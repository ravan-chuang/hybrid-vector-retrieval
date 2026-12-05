#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

VERSION="17.0.5065.9-3"
PACKAGE="mssql-server-fts.deb"

BASE_URL="https://packages.microsoft.com/ubuntu/24.04/mssql-server-2025/pool/main/m/mssql-server-fts"

URL="${BASE_URL}/mssql-server-fts_${VERSION}_amd64.deb"

EXPECTED_SHA256="ae31f20bb1f868f3096b2b60d60f8562b5e31b208815d65e27829cf9282b7360"

checksum() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "No SHA-256 utility found." >&2
        return 1
    fi
}

echo "=== SQL Server 2025 FTS Dependency ==="
echo "Version: ${VERSION}"
echo "Architecture: amd64"

if [[ -f "${PACKAGE}" ]]; then
    ACTUAL_SHA256="$(checksum "${PACKAGE}")"

    if [[ "${ACTUAL_SHA256}" == "${EXPECTED_SHA256}" ]]; then
        echo "[PASS] Existing package checksum verified"
        echo "[SKIP] Download not required"
        exit 0
    fi

    echo "[FAIL] Existing package checksum mismatch" >&2
    echo "Move the existing package before retrying." >&2
    exit 1
fi

TEMP_FILE="$(mktemp "${PACKAGE}.XXXXXX")"

trap 'rm -f "${TEMP_FILE}"' EXIT

echo "[DOWNLOAD] ${URL}"

curl \
    --fail \
    --location \
    --retry 3 \
    --connect-timeout 30 \
    --output "${TEMP_FILE}" \
    "${URL}"

ACTUAL_SHA256="$(checksum "${TEMP_FILE}")"

if [[ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]]; then
    echo "[FAIL] SHA-256 mismatch" >&2
    echo "Expected: ${EXPECTED_SHA256}" >&2
    echo "Actual:   ${ACTUAL_SHA256}" >&2
    exit 1
fi

mv "${TEMP_FILE}" "${PACKAGE}"

echo "[PASS] SHA-256 verified"
echo "[PASS] FTS package ready"
