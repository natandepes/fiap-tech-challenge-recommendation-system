"""Standalone CLI script to validate the local development environment.

Run with: uv run python scripts/validate_env.py

Checks Python version, availability of heavy dependencies, and that
Settings can be instantiated from the current environment/.env file.
Logs a pass/fail summary and exits with code 1 if any check fails.
"""

import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def check_python_version() -> tuple[bool, str]:
    """Verify the running interpreter is Python 3.12 or newer."""
    major, minor = sys.version_info.major, sys.version_info.minor
    ok = (major, minor) >= (3, 12)
    return ok, f"Python version: {major}.{minor} ({'ok' if ok else 'requires >=3.12'})"


def check_imports() -> tuple[bool, str]:
    """Verify torch, sklearn, mlflow, and numpy import successfully."""
    modules = ["torch", "sklearn", "mlflow", "numpy"]
    missing = []
    for module_name in modules:
        try:
            __import__(module_name)
        except ImportError:
            missing.append(module_name)
    ok = not missing
    if ok:
        return True, f"Imports: {', '.join(modules)} (ok)"
    return False, f"Imports: missing {', '.join(missing)}"


def check_settings() -> tuple[bool, str]:
    """Verify Settings() instantiates without error."""
    try:
        from reco_system.config import Settings

        Settings()
    except Exception as exc:  # noqa: BLE001 - report any failure to the user
        return False, f"Settings: failed to instantiate ({exc})"
    return True, "Settings: instantiated successfully (ok)"


def main() -> int:
    """Run all environment checks and log a pass/fail summary."""
    checks = [check_python_version, check_imports, check_settings]
    results = [check() for check in checks]

    for ok, message in results:
        logger.log(
            logging.INFO if ok else logging.ERROR,
            "[%s] %s",
            "PASS" if ok else "FAIL",
            message,
        )

    if all(ok for ok, _ in results):
        logger.info("Environment OK.")
        return 0

    logger.error("Environment validation failed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
