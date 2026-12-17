---
title: Scam Check
emoji: 🛡️
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Check an SMS or email for scam signs (English, Vietnamese)
---

# Scam Check (demo)

Paste a text message or email and get a verdict (`SCAM`, `SUSPICIOUS` or `NO_RED_FLAGS_FOUND`), the reasons,
and what to do next, in English or Vietnamese. There is never a "safe" verdict: always contact the
organisation through its official app or number.

This demo runs on a free CPU: deterministic checks, domain age (RDAP) and a small classifier. The full system
also has a local LLM that reads the messages the classifier is unsure about; it is not part of this demo.
Messages are not stored. Link blocklist lookups are off here.

Source, method and results: https://github.com/Yv4cs/Security-scam-check-agent
