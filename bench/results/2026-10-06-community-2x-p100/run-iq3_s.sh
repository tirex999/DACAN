#!/bin/sh
cd "/home/lech/DACAN"
exec "/home/lech/DACAN/.venv/bin/python" "/home/lech/DACAN/serve/server.py" "--engine" "dacan" "--config" "/home/lech/DACAN/dacan-iq3_s.json" "--port" "8080" "--open"
