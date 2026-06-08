#!/usr/bin/env python3
"""
Generate a daily Kite Connect access token.

Zerodha only gives you API key + secret in the developer console.
The access token is created each morning by logging in once:

  1. python3 kite_login.py
  2. Open the printed URL and log in with your Zerodha credentials
  3. After login, Zerodha redirects to your app's redirect URL, e.g.:
       http://127.0.0.1/?request_token=XXXX&action=login&status=success
  4. Paste the full redirect URL (or just the request_token) when prompted
  5. This script exchanges it for an access token and saves it to .env

Prerequisites:
  - Redirect URL configured in https://developers.kite.trade/apps
    (e.g. http://127.0.0.1/ or http://localhost:8080/)
  - KITE_API_KEY and KITE_API_SECRET set in .env

Tokens expire at ~6 AM IST the next day — repeat this flow each trading day.
"""

import os
import re
import sys
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

ENV_PATH = Path(__file__).parent / ".env"


def _load_credentials() -> tuple[str, str]:
    load_dotenv(ENV_PATH)
    api_key = os.getenv("KITE_API_KEY", "").strip().strip('"').strip("'")
    api_secret = os.getenv("KITE_API_SECRET", "").strip().strip('"').strip("'")
    if not api_key or not api_secret:
        print("Error: set KITE_API_KEY and KITE_API_SECRET in .env first.")
        sys.exit(1)
    return api_key, api_secret


def _parse_request_token(user_input: str) -> str:
    """Accept raw token or full redirect URL."""
    value = user_input.strip().strip('"').strip("'")
    if not value:
        raise ValueError("Empty input")

    if "request_token=" in value:
        parsed = urlparse(value)
        params = parse_qs(parsed.query)
        tokens = params.get("request_token", [])
        if not tokens:
            raise ValueError("No request_token found in URL")
        return tokens[0]

    return value


def _save_access_token(token: str) -> None:
    if not ENV_PATH.exists():
        ENV_PATH.write_text(f"KITE_ACCESS_TOKEN={token}\n")
        return

    text = ENV_PATH.read_text()
    pattern = r"^KITE_ACCESS_TOKEN\s*=.*$"
    replacement = f'KITE_ACCESS_TOKEN="{token}"'

    if re.search(pattern, text, flags=re.MULTILINE):
        text = re.sub(pattern, replacement, text, count=1, flags=re.MULTILINE)
    else:
        text = text.rstrip() + f"\n{replacement}\n"

    ENV_PATH.write_text(text)


def main() -> None:
    api_key, api_secret = _load_credentials()

    try:
        from kiteconnect import KiteConnect
    except ImportError:
        print("Error: kiteconnect not installed. Run: pip3 install -r requirements.txt")
        sys.exit(1)

    kite = KiteConnect(api_key=api_key)
    login_url = kite.login_url()

    print("\n" + "=" * 60)
    print("Kite Connect — daily login")
    print("=" * 60)
    print("\nStep 1: Open this URL and log in with Zerodha:\n")
    print(login_url)
    print("\nStep 2: After login, copy the FULL redirect URL from your browser")
    print("        (must contain request_token=...)\n")

    try:
        webbrowser.open(login_url)
        print("(Opened in your default browser)\n")
    except Exception:
        pass

    raw = input("Paste redirect URL or request_token: ").strip()
    try:
        request_token = _parse_request_token(raw)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print("\nExchanging request token for access token...")
    try:
        session = kite.generate_session(request_token, api_secret=api_secret)
    except Exception as e:
        print(f"Error: token exchange failed — {e}")
        print("\nCommon causes:")
        print("  - request_token already used (each token is one-time)")
        print("  - request_token expired (complete login within a few minutes)")
        print("  - redirect URL in Kite app settings doesn't match your login")
        sys.exit(1)

    access_token = session["access_token"]
    _save_access_token(access_token)

    print("\nSuccess!")
    print(f"  User ID      : {session.get('user_id', '—')}")
    print(f"  Access token : saved to .env as KITE_ACCESS_TOKEN")
    print("\nYou can now run:  python3 main.py run --symbol NIFTY")
    print("Repeat this script tomorrow morning before market open.\n")


if __name__ == "__main__":
    main()
