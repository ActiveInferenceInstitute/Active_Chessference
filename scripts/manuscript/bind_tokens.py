"""Write ``docs/manuscript/hydration_bindings.json`` from ``docs/manuscript/tokens.json``.

``tokens.json`` declares prose tokens two ways:

* ``tokens``: each token maps to a JSON pointer inside a receipt, a format
  and a description;
* ``families``: rules that generate tokens from every member of a receipt list
  or object, so a new player, sweep point or contrast in a receipt is bound
  without hand-editing. A family names a ``prefix``, an ``each`` pointer to the
  list or object (one ``*`` segment may iterate an object's keys or a list's
  indices), the ``key`` field that names a list member (object members are
  named by their key), and ``fields`` mapping a token suffix to a relative
  pointer (empty for a member that is itself a scalar) and format. Token
  names are ``PREFIX[_WILDCARD]_MEMBER_SUFFIX`` in upper case with every
  non-alphanumeric run replaced by ``_``. Members whose field is missing or
  null produce no token.

This script resolves every pointer against the current receipt (refusing a
missing value for an explicit token), records the receipt's SHA-256, and
writes the bindings that ``hydrate.py`` enforces. Run it deliberately after
reviewing a new receipt; it never invents or edits a value.

    uv run --locked --no-sync python scripts/manuscript/bind_tokens.py [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TOKENS = ROOT / "docs" / "manuscript" / "tokens.json"
BINDINGS = ROOT / "docs" / "manuscript" / "hydration_bindings.json"
SCHEMA = "manuscript-hydration-bindings-v1"
_MISSING = object()


def resolve(document: Any, pointer: str) -> Any:
    node = document
    for raw in pointer.lstrip("/").split("/"):
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            node = node[int(key)]
        elif isinstance(node, dict) and key in node:
            node = node[key]
        else:
            raise KeyError(f"pointer {pointer} has no member {key!r}")
    return node


def _try(document: Any, pointer: str) -> Any:
    try:
        return resolve(document, pointer)
    except (KeyError, IndexError, ValueError):
        return _MISSING


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").upper()


def _escape(segment: str) -> str:
    return str(segment).replace("~", "~0").replace("/", "~1")


def _members(document: Any, each: str) -> list[tuple[str | None, str]]:
    """Expand one optional ``*`` segment: ``(wildcard value, concrete pointer)`` pairs."""
    if "/*/" not in each and not each.endswith("/*"):
        return [(None, each)]
    head, _, tail = each.partition("/*")
    node = _try(document, head)
    if isinstance(node, dict):
        keys = [str(k) for k in node]
    elif isinstance(node, list):
        keys = [str(i) for i in range(len(node))]
    else:
        return []
    return [(k, f"{head}/{_escape(k)}{tail}") for k in keys]


def expand_family(family: dict[str, Any], document: Any) -> dict[str, dict[str, Any]]:
    """Concrete token entries (name -> pointer, format, about) for one family."""
    out: dict[str, dict[str, Any]] = {}
    for wildcard, base in _members(document, family["each"]):
        node = _try(document, base)
        if isinstance(node, dict) and "key" not in family:
            members = [(str(k), f"{base}/{_escape(str(k))}") for k in node]
        elif isinstance(node, list):
            members = []
            for i, item in enumerate(node):
                name = item.get(family["key"]) if isinstance(item, dict) else None
                if name is not None:
                    members.append((str(name), f"{base}/{i}"))
        else:
            continue
        for member, pointer in members:
            stem = "_".join(
                part for part in (family["prefix"], slug(wildcard or ""), slug(member)) if part
            )
            for suffix, field in family["fields"].items():
                full = f"{pointer}/{field['pointer']}" if field["pointer"] else pointer
                value = _try(document, full)
                if value is _MISSING or value is None or isinstance(value, (dict, list)):
                    continue
                about = family.get("about", "{member} {suffix}").format(
                    member=member, wildcard=wildcard or "", suffix=suffix.lower()
                )
                out[f"{stem}_{suffix}"] = {
                    "pointer": full,
                    "format": field["format"],
                    "about": about,
                    **({"source": family["source"]} if "source" in family else {}),
                }
    return out


def all_tokens(spec: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Explicit tokens plus every family expansion against the current receipts."""
    spec = spec if spec is not None else json.loads(TOKENS.read_text(encoding="utf-8"))
    tokens: dict[str, dict[str, Any]] = dict(spec["tokens"])
    documents: dict[str, Any] = {}
    for family in spec.get("families", []):
        source = family.get("source", spec["default_source"])
        if source not in documents:
            documents[source] = json.loads((ROOT / source).read_text(encoding="utf-8"))
        expanded = expand_family(family, documents[source])
        if not expanded:
            raise SystemExit(f"token family {family['prefix']} ({family['each']}) matched nothing")
        for name, entry in expanded.items():
            if name in tokens:
                raise SystemExit(f"{name}: family token collides with an explicit token")
            tokens[name] = entry
    return tokens


def build() -> dict[str, Any]:
    spec = json.loads(TOKENS.read_text(encoding="utf-8"))
    claims = []
    digests: dict[str, str] = {}
    documents: dict[str, Any] = {}
    for token, entry in sorted(all_tokens(spec).items()):
        source = entry.get("source", spec["default_source"])
        if source not in documents:
            data = (ROOT / source).read_bytes()
            digests[source] = hashlib.sha256(data).hexdigest()
            documents[source] = json.loads(data)
        value = resolve(documents[source], entry["pointer"])
        if isinstance(value, (dict, list)) or value is None:
            raise SystemExit(f"{token}: pointer {entry['pointer']} does not name a scalar")
        claims.append(
            {
                "token": token,
                "source_path": source,
                "source_sha256": digests[source],
                "extract": {"kind": "pointer", "pointer": entry["pointer"]},
                "format": entry["format"],
                "about": entry["about"],
            }
        )
    return {
        "schema_version": SCHEMA,
        "note": [
            "Generated by scripts/manuscript/bind_tokens.py from docs/manuscript/tokens.json.",
            "Each token names the receipt, the JSON pointer and the receipt digest;",
            "scripts/manuscript/hydrate.py refuses a moved receipt or an unbound token.",
        ],
        "claims": claims,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the bindings are stale")
    args = parser.parse_args(argv)
    text = json.dumps(build(), indent=2, ensure_ascii=False) + "\n"
    current = BINDINGS.read_text(encoding="utf-8") if BINDINGS.is_file() else None
    if args.check:
        if current != text:
            print("hydration bindings are stale; run bind_tokens.py", file=sys.stderr)
            return 1
        print("hydration bindings are current")
        return 0
    BINDINGS.write_text(text, encoding="utf-8")
    print(f"bound {len(json.loads(text)['claims'])} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
