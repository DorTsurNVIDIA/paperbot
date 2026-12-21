#!/bin/bash
# Run from a reviewed checkout on storage shared by login and compute nodes.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mkdir -p .paperbot
chmod 700 .paperbot
if [[ -e .paperbot/next-job ]]; then
    echo "Stop the old schedule before changing deployments." >&2
    exit 1
fi
if [[ $# -gt 0 ]]; then
    install -m 600 "$1" .paperbot/cluster.env
elif [[ ! -s .paperbot/cluster.env ]]; then
    echo "Pass the path to your cluster profile (see deploy/cluster.env.example)." >&2
    exit 1
fi
/usr/bin/python3 -m pip install --upgrade -r deploy/requirements.txt --target .paperbot/packages
if [[ ! -d .paperbot/state ]]; then
    /usr/bin/python3 -m agent.cluster init
fi
echo "Ready. Run python3 -m agent.cluster audit for a read-only scoring test."
