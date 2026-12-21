#!/bin/bash
set -eu
umask 077
export PATH=/usr/local/bin:/usr/bin:/bin
export PYTHONPATH="$PWD/.paperbot/packages"
exec /usr/bin/python3 -m agent.cluster "$@"
