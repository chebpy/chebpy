# Copyright (c) 2025 Jebel Quant Research
# SPDX-License-Identifier: MIT
"""Fail-closed publisher guards shared by the shipped GitHub release workflows.

Run with Python 3.11+ from the checked-out release root. Configuration comes from
the step environment; only validated values are appended to GITHUB_OUTPUT.
These guards never publish packages or print untrusted configuration values.
"""

from __future__ import annotations

import argparse
import ipaddress
import os
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import SplitResult, unquote, urlsplit


class PublisherError(ValueError):
    """Reject publisher configuration with a credential-free diagnostic."""


def _valid_hostname(host: str) -> bool:
    """Check DNS label syntax without resolving or contacting the host."""
    return len(host) <= 253 and all(
        re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label) for label in host.split(".")
    )


def _unsafe_characters(value: str) -> bool:
    """Detect characters unsafe for the single-line URL output contract."""
    return any(c.isspace() or ord(c) < 32 or ord(c) == 127 or c in '<>\\`"' for c in value)


def _port_in_range(url: SplitResult) -> bool:
    """Accept a missing port or one in 1..65535; ``url.port`` raises ValueError when malformed."""
    return url.port is None or 1 <= url.port <= 65535


def _https_without_credentials(url: SplitResult) -> bool:
    """Require HTTPS with no userinfo and a well-formed optional port."""
    return (
        url.scheme == "https"
        and not url.username
        and not url.password
        and "@" not in url.netloc
        and _port_in_range(url)
        and not url.netloc.endswith(":")
    )


def _endpoint_host(host: str) -> bool:
    """Accept any IP address or a syntactically valid hostname, private ones included."""
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return len(host) <= 253 and _valid_hostname(host.removesuffix("."))
    return True


def valid_endpoint(value: str) -> bool:
    """Accept credential-free HTTPS upload endpoints, including private hosts."""
    try:
        url = urlsplit(value)
        return bool(
            url.netloc
            and _https_without_credentials(url)
            and _endpoint_host(url.hostname or "")
            and not _unsafe_characters(value)
        )
    except ValueError:
        return False


def _public_hostname(host: str) -> bool:
    """Accept a fully qualified hostname that is not a local or internal name."""
    return bool(
        "." in host
        and not host.endswith(".")
        and re.search(r"[A-Za-z]", host.rsplit(".", 1)[-1])
        and not host.endswith((".localhost", ".local", ".internal"))
        and _valid_hostname(host)
    )


def _public_host(host: str) -> bool:
    """Accept a globally routable IP address or a public hostname."""
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        return _public_hostname(host)


def _public_artifact_url(value: str) -> bool:
    """Check that ``value`` is one public, credential-free HTTPS URL."""
    try:
        url = urlsplit(value)
        return (
            value.startswith("https://")
            and _https_without_credentials(url)
            and _public_host(url.hostname or "")
            and not _unsafe_characters(unquote(value))
        )
    except ValueError:
        return False


def validate_artifact_url(value: str) -> dict[str, str]:
    """Return the optional public artifact URL output, or reject it without echoing it."""
    if not value:
        return {}
    if not _public_artifact_url(value):
        message = "Publisher artifact-url must be one public credential-free HTTPS URL"
        raise PublisherError(message)
    return {"artifact_url": value}


def _validate_crates(layer: str | None, artifacts: str | None) -> bool:
    """Decide whether crates.io publishing may run (#1847).

    Opt-in only: ``pypi`` stays the default, and on a Rust project it publishes nothing,
    because no Python distribution is ever built there. Asking for ``crates`` on any other
    layer, or without knowing whether crates were built, is a configuration error rather
    than a silent no-op.
    """
    if layer != "rust":
        message = "RELEASE_PUBLISHER=crates requires the Rust layer"
        raise PublisherError(message)
    if artifacts not in {"true", "false"}:
        message = "Missing or invalid artifacts output"
        raise PublisherError(message)
    return artifacts == "true"


def _publishable_on_pypi(root: Path) -> bool:
    """Refuse a project that marks itself ``Private :: Do Not Upload``."""
    with (root / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream).get("project", {})
    return "Private :: Do Not Upload" not in project.get("classifiers", [])


def _require_custom_action(publish: bool, root: Path) -> None:
    """Require a buildable package and the consumer's own release-publish action."""
    if not publish:
        message = "Custom publishing requires a buildable Python package"
        raise PublisherError(message)
    action = root / ".github/actions/release-publish"
    if not any((action / name).is_file() for name in ("action.yml", "action.yaml")):
        message = "Custom publishing requires .github/actions/release-publish/action.yml or action.yaml"
        raise PublisherError(message)


def _python_publish(mode: str, buildable: str, endpoint: str, root: Path) -> bool:
    """Decide whether a Python publisher (``pypi``, ``custom`` or ``none``) publishes."""
    publish = mode != "none" and buildable == "true"
    if mode == "pypi" and publish:
        publish = _publishable_on_pypi(root)
        if publish and endpoint and not valid_endpoint(endpoint):
            message = "Invalid PYPI_REPOSITORY_URL; expected a credential-free HTTPS endpoint"
            raise PublisherError(message)
    if mode == "custom":
        _require_custom_action(publish, root)
    return publish


def validate_publisher(
    mode: str,
    buildable: str,
    endpoint: str,
    tag: str,
    root: Path = Path("."),
    layer: str | None = None,
    artifacts: str | None = None,
) -> dict[str, str]:
    """Resolve publisher outputs, checking metadata and custom-action availability.

    ``layer`` and ``artifacts`` are the build job's outputs of the same names. Only the
    ``crates`` publisher reads them; the Python publishers decide on ``buildable`` alone.
    """
    mode = mode or "pypi"
    if mode not in {"pypi", "custom", "crates", "none"}:
        message = "RELEASE_PUBLISHER must be pypi, custom, crates, or none"
        raise PublisherError(message)
    if buildable not in {"true", "false"}:
        message = "Missing or invalid buildable output"
        raise PublisherError(message)
    if mode == "crates":
        return {
            "publisher": mode,
            "should_publish": str(_validate_crates(layer, artifacts)).lower(),
            "public_pypi": "false",
            "version": tag.removeprefix("v"),
        }
    publish = _python_publish(mode, buildable, endpoint, root)
    return {
        "publisher": mode,
        "should_publish": str(publish).lower(),
        "public_pypi": str(publish and mode == "pypi" and not endpoint).lower(),
        "version": tag.removeprefix("v"),
    }


def require_distributions(directory: Path, publisher: str = "pypi") -> None:
    """Require at least one already-built distribution, without modifying files.

    A wheel or sdist for the Python publishers; a ``.crate`` for ``crates``.
    """
    patterns: tuple[str, ...]
    if publisher == "crates":
        patterns, kind = ("*.crate",), "crate"
    else:
        patterns, kind = ("*.whl", "*.tar.gz"), "wheel or sdist"
    if not any(p.is_file() for pattern in patterns for p in directory.glob(pattern)):
        message = f"Required dist artifact contains no {kind}"
        raise PublisherError(message)


def main(argv: Sequence[str] | None = None, environment: Mapping[str, str] | None = None) -> int:
    """Run a workflow guard and report expected errors without leaking configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate-publisher", "require-distributions", "validate-artifact-url"))
    args = parser.parse_args(argv)
    env = os.environ if environment is None else environment
    try:
        outputs = {}
        if args.command == "validate-publisher":
            outputs = validate_publisher(
                env["RELEASE_PUBLISHER"],
                env["BUILDABLE"],
                env["PYPI_REPOSITORY_URL"],
                env["TAG"],
                layer=env.get("LAYER"),
                artifacts=env.get("ARTIFACTS"),
            )
        elif args.command == "require-distributions":
            require_distributions(Path(env["ARTIFACTS_DIR"]), env.get("RELEASE_PUBLISHER") or "pypi")
        else:
            outputs = validate_artifact_url(env["ARTIFACT_URL"])
        if outputs:
            with Path(env["GITHUB_OUTPUT"]).open("a") as output:
                for key, value in outputs.items():
                    print(f"{key}={value}", file=output)
    except PublisherError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    except (KeyError, OSError, ValueError, TypeError, AttributeError):
        print("::error::Missing or invalid publisher configuration or output file", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
