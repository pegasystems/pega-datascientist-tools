"""Read and write a sample specification as a configuration file.

The file is the hierarchy a person thinks in: actions, their channels, and
the treatments in each channel. The records of :mod:`.schema` are flat and
repeat what the generator needs, so everything that follows from the place
in the hierarchy (owner, channel, configuration) is not in the file, and
everything that can be derived (identifiers, baselines, equal volume shares)
or equals a default can be left out.

A treatment that many actions use can be described once, in the list
``treatments`` of the file, and named where it is used.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import MISSING, fields, is_dataclass
from functools import cache
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Any, Literal, get_args, get_origin, get_type_hints
from typing import Union as TypingUnion  # noqa: TID251 - what ``Literal[...] | None`` is before Python 3.14

from ..utils.namespaces import MissingDependenciesException
from ._spec import SampleSpec
from .schema import Action, ActionChannel, Channel, Configuration, Predictor, Story, Treatment

if TYPE_CHECKING:
    import os

FORMAT = 1
"""Version of the file format, written as ``format``."""

_LINE = 120
_YAML = (".yaml", ".yml")
_NOTHING_BY_DEFAULT = ("stories", "cases", "subject_ids", "experiments")
_NESTED = "treatments"
_SHARED = ("description", "placement", "attributes")
"""Fields of a treatment that the list of shared treatments can hold."""
_BY_PLACE = {
    SampleSpec: (_NESTED,),
    Action: ("channels",),
    ActionChannel: ("treatment_ids",),
    Treatment: ("action_id", "channel", "direction", "configuration"),
}
"""Fields that the place in the file gives, so they are not fields of the file."""
_FILE_DEFAULTS: dict[type, dict[str, Any]] = {
    Action: {"start_day": 0, "rate_multiplier": 1.0},
    ActionChannel: {"volume_weight": 1.0},
    Treatment: {"rate_multiplier": 1.0},
    Configuration: {
        "context_keys": ("Issue", "Group", "Name", "Direction", "Channel", "Treatment"),
        "start_day": 0,
        "prehistory": True,
        "role": "standard",
    },
    Predictor: {"baseline_eligible": True, "missing_probability": 0.0, "signal_role": ""},
    Story: {"recovery_days": 0, "ctr_multiplier": 1.0, "positive_only": False},
}
"""Defaults of the file for fields that the Python record requires."""
_WORDS = {str: "text", int: "a whole number", float: "a number", bool: "true or false", type(None): "null"}


@cache
def _hints(cls: type) -> dict[str, Any]:
    return get_type_hints(cls)


@cache
def _defaults(cls: type) -> dict[str, Any]:
    """The value of every field of a record that a file can leave out."""
    defaults = {}
    for field in fields(cls):
        if field.default is not MISSING:
            defaults[field.name] = field.default
        elif type(None) in get_args(_hints(cls)[field.name]):
            defaults[field.name] = None
    return {**defaults, **_FILE_DEFAULTS.get(cls, {})}


# What follows from other values. Reading fills these in, writing leaves them out.


def _action_id(action: Mapping[str, Any]) -> str:
    return f"{action.get('issue')}/{action.get('group')}/{action.get('name')}"


def _treatment_derived(name: str | None, action_id: str, member: Mapping[str, Any], siblings: int) -> dict[str, Any]:
    return {
        "id": f"{action_id}/{member['channel']}/{member['direction']}/{name}",
        "volume_share": 1 / siblings,
    }


# Reading


def _describe(value: object) -> str:
    if isinstance(value, Mapping):
        return "a group of fields"
    if isinstance(value, list):
        return "a list"
    return "null" if value is None else f"{json.dumps(value, default=str)}"


def _expected(where: str, what: str, value: object) -> ValueError:
    return ValueError(f"{where}: expected {what}, got {_describe(value)}.")


def _is_record(hint: Any) -> bool:
    return isinstance(hint, type) and is_dataclass(hint)


def _convert(hint: Any, value: Any, where: str) -> Any:
    """Return a value of the file as the type of its field, or say where and why it is not one."""
    origin, arguments = get_origin(hint), get_args(hint)
    if origin in (TypingUnion, UnionType):
        return _convert(_member(arguments, value), value, where)
    if origin is Literal:
        if value not in arguments:
            raise _expected(where, f"one of {', '.join(map(str, arguments))}", value)
        return value
    if origin is tuple:
        if not isinstance(value, list):
            raise _expected(where, "a list", value)
        if arguments[-1] is Ellipsis:
            return tuple(_convert(arguments[0], item, f"{where}[{i}]") for i, item in enumerate(value))
        if len(value) != len(arguments):
            raise _expected(where, f"a list of {len(arguments)} values", value)
        return tuple(
            _convert(item_hint, item, f"{where}[{i}]")
            for i, (item_hint, item) in enumerate(zip(arguments, value, strict=True))
        )
    if origin is Mapping:
        if not isinstance(value, Mapping):
            raise _expected(where, "a group of fields", value)
        for name in value:
            if not isinstance(name, str):
                raise ValueError(f"{where}: expected names that are text, got {_describe(name)}.")
        return {name: _convert(arguments[1], item, f"{where}.{name}") for name, item in value.items()}
    if _is_record(hint):
        return _record(hint, value, where)
    accepted = (int, float) if hint is float else hint
    if not isinstance(value, accepted) or (isinstance(value, bool) and hint is not bool):
        raise _expected(where, _WORDS[hint], value)
    return value


def _member(members: tuple[Any, ...], value: Any) -> Any:
    """The member of a union that a value of the file is meant for."""
    if isinstance(value, Mapping):
        records = [m for m in members if get_origin(m) is Mapping or _is_record(m)]
        candidates = sorted(records, key=lambda m: -len(value.keys() & _hints(m).keys()) if _is_record(m) else 0)
    elif isinstance(value, list):
        candidates = [m for m in members if get_origin(m) is tuple]
    else:
        candidates = [m for m in members if isinstance(m, type) and type(value) is m]
    return next(iter(candidates or [m for m in members if m is not type(None)]))


def _values(cls: type, data: object, where: str, nested: tuple[str, ...] = ()) -> dict[str, Any]:
    """The fields of one record as the file has them, checked by name and type."""
    if not isinstance(data, Mapping):
        raise _expected(where, "a group of fields", data)
    known = {name: hint for name, hint in _hints(cls).items() if name not in _BY_PLACE.get(cls, ())}
    unknown = [str(name) for name in data if name not in known and name not in nested]
    if unknown:
        allowed = ", ".join(sorted({*known, *nested}))
        raise ValueError(f"{where}: unknown field {', '.join(unknown)}. The fields are {allowed}.")
    return {name: _convert(known[name], value, f"{where}.{name}") for name, value in data.items() if name in known}


def _record(cls: type, data: object, where: str, nested: tuple[str, ...] = (), **given: Any) -> Any:
    """One record: the fields of the file, completed with what is given and the defaults."""
    values = {**_defaults(cls), **given, **_values(cls, data, where, nested)}
    if cls is Predictor and "id" in values:
        values.setdefault("correlation_family", values["id"])
    missing = [field.name for field in fields(cls) if field.name not in values]
    if missing:
        raise ValueError(f"{where}: missing field {', '.join(missing)}.")
    return cls(**values)


def _items(data: Mapping[str, Any], name: str, where: str) -> list[Any]:
    value = data.get(name)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{where}.{name}: expected a list with at least one item.")
    return value


def _read_shared(data: object) -> dict[str, dict[str, Any]]:
    """The treatments that actions can use by name, with the fields each of them gives."""
    if data is None:
        return {}
    if not isinstance(data, list):
        raise _expected(_NESTED, "a list", data)
    shared: dict[str, dict[str, Any]] = {}
    for i, item in enumerate(data):
        where = f"{_NESTED}[{i}]"
        if isinstance(item, Mapping):
            other = [str(name) for name in item if name not in ("name", *_SHARED)]
            if other:
                allowed = ", ".join(sorted(("name", *_SHARED)))
                raise ValueError(f"{where}: unknown field {', '.join(other)}. The fields are {allowed}.")
        values = _values(Treatment, item, where)
        name = values.pop("name", None)
        if name is None:
            raise ValueError(f"{where}: missing field name.")
        if name in shared:
            raise ValueError(f"{where}: there is already a treatment {name}.")
        shared[name] = values
    return shared


def _read_action(
    data: Any,
    where: str,
    channels: Mapping[tuple[str, str], Channel],
    shared: Mapping[str, Mapping[str, Any]],
) -> tuple[Action, list[Treatment]]:
    head = _values(Action, data, where, ("channels",))
    action_id = head.get("id", _action_id(head))
    rate = head.get("rate_multiplier", _defaults(Action)["rate_multiplier"])
    memberships, treatments = [], []
    # An action that is not active needs no channels; any other is offered somewhere.
    idle = head.get("active") is False and not data.get("channels")
    for i, item in enumerate([] if idle else _items(data, "channels", where)):
        place = f"{where}.channels[{i}]"
        member = _values(ActionChannel, item, place, (_NESTED,))
        for name in ("channel", "direction", "configuration"):
            if name not in member:
                raise ValueError(f"{place}: missing field {name}.")
        channel = channels.get((member["channel"], member["direction"]))
        if channel is None:
            raise ValueError(f"{place}: there is no channel {member['channel']} ({member['direction']}).")
        baseline = member.get("baseline_probability", channel.baseline_probability * rate)
        entries = item.get(_NESTED, [])
        if not isinstance(entries, list):
            raise _expected(f"{place}.{_NESTED}", "a list", entries)
        ids = []
        for j, entry in enumerate(entries):
            spot = f"{place}.{_NESTED}[{j}]"
            if isinstance(entry, str):
                if entry not in shared:
                    raise ValueError(f"{spot}: there is no treatment {entry} in the list {_NESTED} of the file.")
                entry = {"name": entry}
            own = _values(Treatment, entry, spot)
            multiplier = own.get("rate_multiplier", _defaults(Treatment)["rate_multiplier"])
            treatment = _record(
                Treatment,
                entry,
                spot,
                **shared.get(own.get("name", ""), {}),
                **_treatment_derived(own.get("name"), action_id, member, len(entries)),
                action_id=action_id,
                channel=member["channel"],
                direction=member["direction"],
                configuration=member["configuration"],
                baseline_probability=baseline * multiplier,
            )
            treatments.append(treatment)
            ids.append(treatment.id)
        memberships.append(
            _record(ActionChannel, item, place, (_NESTED,), baseline_probability=baseline, treatment_ids=tuple(ids))
        )
    action = _record(Action, data, where, ("channels",), id=action_id, channels=tuple(memberships))
    return action, treatments


def parse(data: object) -> SampleSpec:
    """Return the specification that the content of a configuration file describes."""
    if not isinstance(data, Mapping):
        raise _expected("configuration", "a group of fields", data)
    content = dict(data)
    version = content.pop("format", FORMAT)
    if version != FORMAT:
        raise ValueError(f"format: this version of pdstools reads format {FORMAT}, got {_describe(version)}.")
    listed = content.pop("actions", None)
    shared = _read_shared(content.pop(_NESTED, None))
    values = _values(SampleSpec, content, "configuration", ("actions", _NESTED))
    required = [f.name for f in fields(SampleSpec) if f.name not in (*_NOTHING_BY_DEFAULT, "actions", _NESTED)]
    missing = [name for name in required if name not in values]
    if missing:
        raise ValueError(f"configuration: missing field {', '.join(missing)}.")

    channels = {(c.name, c.direction): c for c in values["channels"]}
    actions: list[Action] = []
    treatments: list[Treatment] = []
    for i, item in enumerate(_items({"actions": listed}, "actions", "configuration")):
        action, owned = _read_action(item, f"actions[{i}]", channels, shared)
        actions.append(action)
        treatments.extend(owned)
    if unused := sorted(shared.keys() - {t.name for t in treatments}):
        raise ValueError(f"{_NESTED}: no action uses {', '.join(unused)}.")
    complete: dict[str, Any] = {**dict.fromkeys(_NOTHING_BY_DEFAULT, ()), **values}
    complete |= {"actions": tuple(actions), "treatments": tuple(treatments)}
    return SampleSpec(**complete)


# Writing


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        derived = {"correlation_family": value.id} if isinstance(value, Predictor) else {}
        return _fields(value, derived)
    return [_plain(item) for item in value] if isinstance(value, tuple) else value


def _same(left: object, right: object) -> bool:
    return type(left) is type(right) and left == right


def _fields(record: Any, derived: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of a record that a reader cannot fill in."""
    cls: type = type(record)
    known = {**_defaults(cls), **derived}
    written = {}
    for field in fields(cls):
        value = getattr(record, field.name)
        if field.name in _BY_PLACE.get(cls, ()) or (field.name in known and _same(value, known[field.name])):
            continue
        written[field.name] = {k: _plain(v) for k, v in value} if field.name == "attributes" else _plain(value)
    return written


def _shared_fields(treatment: Treatment) -> dict[str, Any]:
    fields_written = _fields(treatment, {})
    return {name: fields_written[name] for name in _SHARED if name in fields_written}


def _shared_treatments(spec: SampleSpec) -> dict[str, dict[str, Any]]:
    """What treatments of one name have in common, for every name where at least two describe it the same."""
    versions: dict[str, Counter[tuple[Any, ...]]] = {}
    examples: dict[tuple[str, tuple[Any, ...]], Treatment] = {}
    for treatment in spec.treatments:
        version = tuple(getattr(treatment, name) for name in _SHARED)
        if version != tuple(_defaults(Treatment)[name] for name in _SHARED):
            versions.setdefault(treatment.name, Counter())[version] += 1
            examples.setdefault((treatment.name, version), treatment)
    shared = {}
    for name, counts in versions.items():
        version, uses = counts.most_common(1)[0]
        if uses > 1:
            shared[name] = _shared_fields(examples[name, version])
    return shared


def _treatment_entry(treatment: Treatment, derived: Mapping[str, Any], shared: Mapping[str, Any] | None) -> Any:
    """A treatment as the file has it: its name alone when the shared treatment says the rest."""
    entry = _fields(treatment, derived)
    if shared is None:
        return entry
    for name in _SHARED:
        if name in entry and name in shared and _same(entry[name], shared[name]):
            del entry[name]
        elif name in shared and name not in entry:
            # The shared treatment has a value that this one has not.
            entry[name] = {"attributes": {}, "description": ""}.get(name)
    return treatment.name if entry.keys() == {"name"} else entry


def content(spec: SampleSpec) -> dict[str, Any]:
    """Return the content of the configuration file of a specification."""
    shared = _shared_treatments(spec)
    treatments = {t.id: t for t in spec.treatments}
    channels = {(c.name, c.direction): c for c in spec.channels}
    actions = []
    for action in spec.actions:
        derived = {"id": _action_id({"issue": action.issue, "group": action.group, "name": action.name})}
        entry = _fields(action, derived)
        entry["channels"] = []
        for member in action.channels:
            place = {"channel": member.channel, "direction": member.direction}
            baseline = channels[member.channel, member.direction].baseline_probability * action.rate_multiplier
            item = _fields(member, {"baseline_probability": baseline})
            entries = [
                _treatment_entry(
                    treatment,
                    {
                        **_treatment_derived(treatment.name, action.id, place, len(member.treatment_ids)),
                        "baseline_probability": member.baseline_probability * treatment.rate_multiplier,
                    },
                    shared.get(treatment.name),
                )
                for treatment in (treatments[t] for t in member.treatment_ids)
            ]
            if entries:
                item[_NESTED] = entries
            entry["channels"].append(item)
        if not entry["channels"]:
            del entry["channels"]
        actions.append(entry)
    result: dict[str, Any] = {"format": FORMAT}
    for name in ("application", "application_version", "subject_type"):
        result[name] = getattr(spec, name)
    for name in ("channels", "configurations", "predictor_groups", "predictors"):
        result[name] = _plain(getattr(spec, name))
    if shared:
        result[_NESTED] = [{"name": name, **values} for name, values in shared.items()]
    result["actions"] = actions
    for name in _NOTHING_BY_DEFAULT:
        if getattr(spec, name):
            result[name] = _plain(getattr(spec, name))
    return result


def _json(value: Any, indent: str = "") -> str:
    """JSON with everything that fits on one line on one line."""
    flat = json.dumps(value, ensure_ascii=False)
    if len(indent) + len(flat) <= _LINE or not isinstance(value, (dict, list)):
        return flat
    deeper = indent + "  "
    if isinstance(value, dict):
        lines = [f"{deeper}{json.dumps(k, ensure_ascii=False)}: {_json(v, deeper)}" for k, v in value.items()]
        return "{\n" + ",\n".join(lines) + f"\n{indent}}}"
    return "[\n" + ",\n".join(deeper + _json(item, deeper) for item in value) + f"\n{indent}]"


def _yaml() -> Any:
    try:
        import yaml
    except ImportError:
        raise MissingDependenciesException(["pyyaml"], "a YAML configuration file") from None
    return yaml


def read(path: str | os.PathLike) -> SampleSpec:
    """Read the specification in a JSON or YAML file."""
    file = Path(path)
    text = file.read_text(encoding="utf-8")
    return parse(_yaml().safe_load(text) if file.suffix.lower() in _YAML else json.loads(text))


def write(spec: SampleSpec, path: str | os.PathLike) -> None:
    """Write a specification to a JSON or YAML file."""
    file = Path(path)
    data = content(spec)
    if file.suffix.lower() in _YAML:
        text = _yaml().safe_dump(data, sort_keys=False, allow_unicode=True, width=_LINE)
    else:
        text = _json(data) + "\n"
    file.write_text(text, encoding="utf-8")
