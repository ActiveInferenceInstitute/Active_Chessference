"""Read GNN documents with the pinned upstream parser and project them for binding.

``parse_gnn`` verifies that the installed ``generalized-notation-notation``
distribution is the pinned release and that its parser files carry the pinned
SHA-256 digests, then parses with ``gnn.parsers.markdown_parser``. The local
section reader below is only used to cross-check the upstream section split;
numeric values always come from the upstream parser.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib import metadata, resources, util
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

GNN_DISTRIBUTION = "generalized-notation-notation"
BINDING_SECTION = "ChessBinding"
_SECTION_RE = re.compile(r"^##[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_BINDING_RE = re.compile(r"^chess:([a-z_][a-z0-9_]*)=(.*)$")


class GNNSpecError(ValueError):
    """A GNN document or the parser runtime failed verification."""


@dataclass(frozen=True, slots=True)
class ParserIdentity:
    distribution: str
    version: str
    tag: str
    commit: str

    def to_json(self) -> dict[str, str]:
        return {
            "distribution": self.distribution,
            "version": self.version,
            "tag": self.tag,
            "commit": self.commit,
        }


@dataclass(frozen=True)
class Variable:
    name: str
    dimensions: tuple[int, ...]
    references: tuple[str | None, ...]
    data_type: str
    comment: str | None = None


@dataclass(frozen=True)
class GNNSpec:
    """A parsed GNN document: sections, variables, tensors, edges and bindings."""

    path: str
    sha256: str
    model_name: str
    sections: Mapping[str, str]
    variables: Mapping[str, Variable]
    parameters: Mapping[str, Any]
    model_parameters: Mapping[str, Any]
    connections: tuple[tuple[str, str, str], ...]
    bindings: Mapping[str, str]
    ontology: Mapping[str, str]
    time_horizon: int | None
    parser: ParserIdentity | None = field(default=None)

    def tensor(self, name: str) -> NDArray[np.float64]:
        """Return an inline parameter as an array with its declared shape."""
        if name not in self.parameters:
            raise KeyError(f"{name} has no InitialParameterization value")
        value = np.asarray(self.parameters[name], dtype=np.float64)
        declared = self.variables[name].dimensions if name in self.variables else None
        if declared is not None and value.shape != declared:
            if value.ndim == len(declared) + 1 and value.shape[0] == 1:
                value = value[0]
            elif value.size == int(np.prod(declared)) and len(declared) == 1:
                value = value.reshape(declared)
        if declared is not None and value.shape != declared:
            raise GNNSpecError(f"{name}: value shape {value.shape} != declared {declared}")
        return value

    def binding(self, key: str) -> str:
        try:
            return self.bindings[key]
        except KeyError:
            raise GNNSpecError(f"{self.path}: ChessBinding lacks chess:{key}") from None

    def binding_list(self, key: str) -> tuple[str, ...]:
        return tuple(item.strip() for item in self.binding(key).split(",") if item.strip())

    def dimension_names(self) -> frozenset[str]:
        """Declarations that only size other variables: no edges and no inline value.

        A dimension token resolves through a StateSpaceBlock declaration, so a
        generated document declares its dynamic dimensions. Such a declaration
        is not a model tensor and not a factor-graph node; a variable that is
        both referenced as a dimension and connected (the authored exemplar's
        ``π``) stays a variable.
        """
        connected = {name for source, _, target in self.connections for name in (source, target)}
        referenced = {
            "π" if reference.strip().lower() == "pi" else reference.strip()
            for variable in self.variables.values()
            for reference in variable.references
            if reference is not None
        }
        return frozenset(
            name
            for name in self.variables
            if name in referenced and name not in connected and name not in self.parameters
        )


def repository_root() -> Path | None:
    root = Path(__file__).resolve().parents[3]
    return root if (root / ".github" / "gnn-pin.json").is_file() else None


def read_pin() -> dict[str, Any]:
    """The importer pin: bundled copy in a wheel, else the checkout's ``.github`` copy."""
    bundled = resources.files("gnn_chess.gnn").joinpath("gnn-pin.json")
    if bundled.is_file():
        data: dict[str, Any] = json.loads(bundled.read_text(encoding="utf-8"))
        return data
    root = repository_root()
    if root is None:
        raise GNNSpecError("no GNN pin found (bundled or .github/gnn-pin.json)")
    checkout_data: dict[str, Any] = json.loads(
        (root / ".github" / "gnn-pin.json").read_text(encoding="utf-8")
    )
    return checkout_data


@cache
def verified_parser() -> ParserIdentity:
    """Verify the installed upstream parser against the pin (version + digests)."""
    pin = read_pin()
    tag, commit, digests = pin.get("tag"), pin.get("commit"), pin.get("parser_files")
    if not isinstance(tag, str) or not tag.startswith("v"):
        raise GNNSpecError("pin has no release tag")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise GNNSpecError("pin commit is not a 40-character id")
    if not isinstance(digests, dict) or "src/gnn/parsers/markdown_parser.py" not in digests:
        raise GNNSpecError("pin lacks the Markdown parser digest")
    try:
        installed = metadata.distribution(GNN_DISTRIBUTION)
    except metadata.PackageNotFoundError as exc:
        raise GNNSpecError(f"{GNN_DISTRIBUTION} is not installed") from exc
    if installed.version != tag.removeprefix("v"):
        raise GNNSpecError(f"expected {GNN_DISTRIBUTION} {tag}, found {installed.version}")
    for source, expected in sorted(digests.items()):
        relative = str(source).removeprefix("src/")
        path = Path(str(installed.locate_file(relative))).resolve()
        module = relative.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        found = util.find_spec(module)
        if found is None or not found.origin or Path(found.origin).resolve() != path:
            raise GNNSpecError(f"{module} does not resolve to the pinned distribution")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise GNNSpecError(f"parser digest mismatch for {source}")
    return ParserIdentity(GNN_DISTRIBUTION, installed.version, tag, commit)


def split_sections(text: str) -> dict[str, str]:
    """Independent section split used to cross-check the upstream parser."""
    matches = list(_SECTION_RE.finditer(text))
    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        name = match.group(1).strip()
        if name in sections:
            raise GNNSpecError(f"duplicate section {name!r}")
        sections[name] = text[match.end() : end].strip()
    return sections


def parse_bindings(body: str) -> dict[str, str]:
    bindings: dict[str, str] = {}
    for raw in body.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _BINDING_RE.match(line)
        if match is None:
            raise GNNSpecError(f"malformed ChessBinding line {raw!r}")
        key, value = match.groups()
        if key in bindings:
            raise GNNSpecError(f"duplicate ChessBinding key chess:{key}")
        bindings[key] = value.strip()
    return bindings


def _ontology(body: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in body.splitlines():
        line = raw.split("#", 1)[0].strip()
        if "=" in line:
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip()
    return result


def parse_gnn(content: bytes, *, path: str = "<memory>") -> GNNSpec:
    """Parse a document with the verified upstream parser and project it."""
    identity = verified_parser()
    from gnn.parsers.markdown_parser import MarkdownGNNParser

    text = content.decode("utf-8")
    result = MarkdownGNNParser().parse_string(text)
    failed = [w for w in result.warnings if w.startswith("Error parsing section")]
    if not result.success or result.errors or failed:
        raise GNNSpecError(
            f"{path}: upstream parser rejected the document: {result.errors + failed}"
        )
    model = result.model
    local = split_sections(text)
    upstream_sections = {k: str(v).strip() for k, v in dict(model.raw_sections).items()}
    if upstream_sections != local:
        raise GNNSpecError(f"{path}: upstream section split disagrees with the source")
    variables: dict[str, Variable] = {}
    for node in model.variables:
        refs = node.constraints.get("dimension_references") or [None] * len(node.dimensions)
        variables[node.name] = Variable(
            name=node.name,
            dimensions=tuple(int(d) for d in node.dimensions),
            references=tuple(refs),
            data_type=node.data_type.value,
            comment=getattr(node, "description", None),
        )
    parameters: dict[str, Any] = {}
    model_parameters: dict[str, Any] = {}
    for node in model.parameters:
        if node.section == "InitialParameterization":
            parameters[node.name] = node.value
        elif node.section == "ModelParameters":
            model_parameters[node.name] = node.value
    connections: list[tuple[str, str, str]] = []
    for edge in model.connections:
        for source in edge.source_variables:
            for target in edge.target_variables:
                connections.append((source, edge.connection_type.value, target))
    time = model.time_specification
    horizon = time.horizon if time is not None and isinstance(time.horizon, int) else None
    return GNNSpec(
        path=path,
        sha256=hashlib.sha256(content).hexdigest(),
        model_name=str(model.model_name),
        sections=local,
        variables=variables,
        parameters=parameters,
        model_parameters=model_parameters,
        connections=tuple(connections),
        bindings=parse_bindings(local.get(BINDING_SECTION, "")),
        ontology=_ontology(local.get("ActInfOntologyAnnotation", "")),
        time_horizon=horizon,
        parser=identity,
    )


def read_gnn(path: str | Path) -> GNNSpec:
    file = Path(path)
    return parse_gnn(file.read_bytes(), path=str(file))
