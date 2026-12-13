# Ethics and scope

This repository is a **personal research / engineering project** about recognising the 3-digit captcha
of my own university's login page, so that my own homework-reminder app can re-login automatically
without me typing the code every time.

## What this project is

- A reproducible ML pipeline: data collection → human labelling → training → evaluation → deployment.
- An educational artifact for my graduate-school application, with honest reporting of accuracy.

## What this project is **not**

- Not a captcha-solving service or public API.
- Not a tool for accessing other people's accounts.
- Not a way to bypass rate limits or security controls. Requests are deliberately throttled
  (`--delay`) and collection is limited to a small number of samples for research.

## Data handling

- Only captcha images and labels are stored; no account names, passwords, cookies or session tokens.
- Raw captcha images and labels are excluded from git (see `.gitignore`).
- If model weights trained on real captchas are released, that is done carefully and only alongside
  this document; synthetic-only weights can be released openly.

## Responsible use

- If you are not the account owner, don't use this.
- If a site's terms prohibit automated login, follow them; this project can be used purely as an OCR
  benchmark with synthetic data.
- Report accuracy honestly, including failures; do not present synthetic-test numbers as real-world
  performance.
