# Reuse the locally verified CPU interpreter. No downloads or source tree in the image.
FROM r2s-sim:a57a09ebf0-9100-v2
WORKDIR /check
COPY --chmod=0444 check.py /opt/check.py
ENTRYPOINT ["/opt/isaaclab/.venv/bin/python", "-IB", "/opt/check.py"]
