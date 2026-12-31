"""Skill metadata, discovery, and progressive prompt generation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class SkillMetadata:
    name: str
    description: str
    license: str | None = None
    compatibility: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)
    allowed_tools: list[str] = field(default_factory=list)
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class Skill:
    metadata: SkillMetadata
    path: Path
    instructions: str = ""

    @property
    def name(self) -> str:
        return self.metadata.name

    @property
    def description(self) -> str:
        return self.metadata.description


def _parse_scalar(value: str) -> object:
    value = value.strip()
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none", "~"}:
        return None
    if value.startswith("[") and value.endswith("]"):
        return [
            item.strip().strip("\"'") for item in value[1:-1].split(",") if item.strip()
        ]
    if value.startswith("{") and value.endswith("}"):
        result: dict[str, object] = {}
        for pair in value[1:-1].split(","):
            if ":" in pair:
                key, item = pair.split(":", 1)
                result[key.strip().strip("\"'")] = _parse_scalar(item)
        return result
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def parse_skill_frontmatter(text: str) -> tuple[dict[str, object], str]:
    """Parse a small YAML-like ``---`` frontmatter block."""
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text

    end = next(
        (index for index in range(1, len(lines)) if lines[index].strip() == "---"),
        None,
    )
    if end is None:
        return {}, text

    fields: dict[str, object] = {}
    current_key: str | None = None
    for line in lines[1:end]:
        if not line.strip():
            continue
        if line[:1].isspace() and current_key:
            existing = fields.get(current_key)
            if isinstance(existing, list):
                existing.append(line.strip())
            else:
                fields[current_key] = f"{existing or ''}\n{line.strip()}".strip()
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        current_key = key.strip().lower().replace("-", "_")
        fields[current_key] = _parse_scalar(value)

    body = "\n".join(lines[end + 1 :]).lstrip("\n")
    return fields, body


parse_frontmatter = parse_skill_frontmatter


def _safe_directory(root: Path, directory: Path) -> Path | None:
    try:
        resolved_root = root.expanduser().resolve(strict=False)
        resolved_directory = directory.expanduser().resolve(strict=False)
        resolved_directory.relative_to(resolved_root)
        return resolved_directory
    except (OSError, RuntimeError, ValueError):
        return None


def discover_skills(root: str | Path) -> list[Skill]:
    """Discover ``SKILL.md`` files below *root*, without following escapes."""
    base = Path(root).expanduser()
    if not base.exists():
        return []
    base = base.resolve(strict=False)

    skills: list[Skill] = []
    for skill_file in sorted(base.rglob("SKILL.md"), key=lambda item: str(item)):
        safe_dir = _safe_directory(base, skill_file.parent)
        if safe_dir is None:
            continue
        try:
            resolved_file = skill_file.resolve(strict=True)
            resolved_file.relative_to(base)
        except (OSError, RuntimeError, ValueError):
            continue
        try:
            skill = load_skill(safe_dir)
        except (OSError, ValueError):
            continue
        if skill is not None:
            skills.append(skill)
    return skills


def load_skill(directory: str | Path) -> Skill:
    directory_path = Path(directory).expanduser()
    directory_path = directory_path.resolve(strict=False)
    skill_file = (directory_path / "SKILL.md").resolve(strict=False)
    try:
        skill_file.relative_to(directory_path)
    except ValueError as exc:
        raise ValueError("skill path escapes its directory") from exc

    if not skill_file.is_file():
        raise FileNotFoundError(f"skill file not found: {skill_file}")
    text = skill_file.read_text(encoding="utf-8")
    fields, instructions = parse_skill_frontmatter(text)
    name = str(fields.pop("name", directory_path.name)).strip()
    description = str(fields.pop("description", "")).strip()
    if not name:
        raise ValueError("skill name must not be empty")

    license_name = fields.pop("license", None)
    compatibility = fields.pop("compatibility", None)
    allowed_tools = fields.pop("allowed_tools", fields.pop("allowed-tools", []))
    if isinstance(allowed_tools, str):
        allowed_tools = [
            item.strip()
            for item in allowed_tools.replace(",", " ").split()
            if item.strip()
        ]
    elif not isinstance(allowed_tools, list):
        allowed_tools = []

    metadata = SkillMetadata(
        name=name,
        description=description,
        license=str(license_name) if license_name is not None else None,
        compatibility=str(compatibility) if compatibility is not None else None,
        metadata={key: value for key, value in fields.pop("metadata", {}).items()}
        if isinstance(fields.get("metadata"), dict)
        else {},
        allowed_tools=[str(item) for item in allowed_tools],
        extra=fields,
    )
    return Skill(metadata=metadata, path=skill_file, instructions=instructions)


def generate_skill_prompt(
    skills: Iterable[Skill],
    *,
    include_instructions: bool = False,
) -> str:
    """Generate a concise prompt listing skills, optionally their instructions."""
    lines = ["<available_skills>"]
    for skill in skills:
        lines.append(f'  <skill name="{_xml_escape(skill.name)}">')
        lines.append(f"    <description>{_xml_escape(skill.description)}</description>")
        if include_instructions:
            lines.append(
                f"    <instructions>{_xml_escape(skill.instructions)}</instructions>"
            )
        lines.append("  </skill>")
    lines.append("</available_skills>")
    return "\n".join(lines)


def generate_progressive_prompt(
    skills: Iterable[Skill],
    *,
    active_names: Iterable[str] | None = None,
) -> str:
    skill_list = list(skills)
    active = set(active_names or [])
    if active:
        active_skills = [skill for skill in skill_list if skill.name in active]
    else:
        active_skills = []
    return generate_skill_prompt(skill_list, include_instructions=False) + (
        "\n" + generate_skill_prompt(active_skills, include_instructions=True)
        if active_skills
        else ""
    )


def _xml_escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


class SkillLoader:
    def __init__(self, roots: str | Path | Iterable[str | Path]) -> None:
        if isinstance(roots, (str, Path)):
            self.roots = [Path(roots)]
        else:
            self.roots = [Path(root) for root in roots]

    def discover(self) -> list[Skill]:
        result: list[Skill] = []
        for root in self.roots:
            result.extend(discover_skills(root))
        return result

    def generate_prompt(self, active_names: Iterable[str] | None = None) -> str:
        return generate_progressive_prompt(self.discover(), active_names=active_names)
