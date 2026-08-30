import json
import re
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

MEAN = "mean"

CHANGE_SUFFIX = "_change_per_s"
VAR_SUFFIX = "_var"
MAX_SUFFIX = "_max"
MIN_SUFFIX = "_min"


class VocabularyError(RuntimeError):
    """The vocabulary file cannot be used, and the operator has to know why."""


def _number(value: float) -> str:
    """The same text C++ gets from snprintf("%.17g")."""
    return "%.17g" % float(value)


def _strip_comments(text: str) -> str:
    """Removes // and /* */ outside string literals, as nlohmann does."""
    out = []
    i, n = 0, len(text)
    in_string = False
    while i < n:
        c = text[i]
        if in_string:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_string = False
            i += 1
            continue
        if c == '"':
            in_string = True
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


@dataclass
class Metric:
    name: str
    ceiling: float
    variance: bool = False
    change_rate: bool = False
    feature_value: bool = True
    feature_max: bool = True
    feature_min: bool = True

    @property
    def value_field(self) -> str:
        return self.name + "_" + MEAN


@dataclass
class Ratio:
    name: str
    numerator: int
    denominator: int


@dataclass
class Vocabulary:
    name: str
    metrics: List[Metric]
    ratios: List[Ratio] = field(default_factory=list)

    RATIO_EPSILON = 1e-9

    @property
    def id(self) -> str:
        return "%08x" % (zlib.crc32(self.canonical_form().encode("utf-8")) & 0xFFFFFFFF)

    def index_of(self, name: str) -> Optional[int]:
        for i, m in enumerate(self.metrics):
            if m.name == name:
                return i
        return None

    def canonical_form(self) -> str:
        out = [self.name]
        for m in self.metrics:
            flags = "".join("1" if f else "0" for f in
                            (m.variance, m.change_rate, m.feature_value,
                             m.feature_max, m.feature_min))
            out.append(";%s|%s|%s|%s" % (m.name, _number(m.ceiling), MEAN, flags))
        for r in self.ratios:
            out.append("#%s|%s|%s" % (r.name, self.metrics[r.numerator].name,
                                      self.metrics[r.denominator].name))
        return "".join(out)

    def feature_names(self) -> List[str]:
        names: List[str] = []
        for m in self.metrics:
            if m.feature_value:
                names.append(m.value_field)
            if m.feature_max:
                names.append(m.name + MAX_SUFFIX)
            if m.feature_min:
                names.append(m.name + MIN_SUFFIX)
        for m in self.metrics:
            if m.change_rate:
                names.append(m.name + CHANGE_SUFFIX)
        for m in self.metrics:
            if m.variance:
                names.append(m.name + VAR_SUFFIX)
        for r in self.ratios:
            names.append(r.name)
        return names

    def record_fields(self) -> Tuple[str, ...]:
        """Every metric field a summary record must carry to become a row."""
        fields: List[str] = []
        for m in self.metrics:
            fields += [m.value_field, m.name + MAX_SUFFIX, m.name + MIN_SUFFIX]
            if m.variance:
                fields.append(m.name + VAR_SUFFIX)
        return tuple(fields)


_NAME = re.compile(r"^[A-Za-z0-9_]{1,32}$")


def _metric_from(entry: dict) -> Metric:
    for key in ("name", "ceiling"):
        if key not in entry:
            raise VocabularyError("a metric is missing its '%s'" % key)
    name = entry["name"]
    if not isinstance(name, str) or not _NAME.match(name):
        raise VocabularyError("metric name %r must be 1-32 characters of [A-Za-z0-9_]" % name)
    ceiling = entry["ceiling"]
    if not isinstance(ceiling, (int, float)) or isinstance(ceiling, bool) or not ceiling > 0:
        raise VocabularyError("metric '%s' has a non-positive ceiling %r" % (name, ceiling))
    if "aggregate" in entry and entry["aggregate"] != MEAN:
        raise VocabularyError(
            "metric '%s' declares aggregate %r, and the only operator is %r. The "
            "'sum' operator was retired: its scale moved with the number of "
            "contributing children instead of with what was measured"
            % (name, entry["aggregate"], MEAN))
    return Metric(
        name=name,
        ceiling=float(ceiling),
        variance=bool(entry.get("variance", False)),
        change_rate=bool(entry.get("change_rate", False)),
        feature_value=bool(entry.get("feature_value", True)),
        feature_max=bool(entry.get("feature_max", True)),
        feature_min=bool(entry.get("feature_min", True)),
    )


def from_dict(raw: dict) -> Vocabulary:
    if not isinstance(raw, dict):
        raise VocabularyError("the metrics vocabulary must be a JSON object")
    name = raw.get("vocabulary")
    if not isinstance(name, str) or not name:
        raise VocabularyError("field 'vocabulary' is missing or empty")

    entries = raw.get("metrics")
    if not isinstance(entries, list) or not entries:
        raise VocabularyError("field 'metrics' is missing or is not a non-empty array")

    metrics = [_metric_from(e) for e in entries]
    seen: Dict[str, int] = {}
    for m in metrics:
        if m.name in seen:
            raise VocabularyError("metric '%s' is declared twice" % m.name)
        seen[m.name] = 1

    vocab = Vocabulary(name=name, metrics=metrics)

    for entry in raw.get("ratios", []) or []:
        for key in ("name", "numerator", "denominator"):
            if key not in entry:
                raise VocabularyError("a ratio needs 'name', 'numerator' and 'denominator'")
        a = vocab.index_of(entry["numerator"])
        b = vocab.index_of(entry["denominator"])
        if a is None or b is None:
            raise VocabularyError("ratio '%s' names a metric that is not declared"
                                  % entry["name"])
        vocab.ratios.append(Ratio(name=entry["name"], numerator=a, denominator=b))

    if not vocab.feature_names():
        raise VocabularyError("the vocabulary produces no features at all")
    duplicates = [n for n in vocab.feature_names()
                  if vocab.feature_names().count(n) > 1]
    if duplicates:
        raise VocabularyError("two features would be called '%s'" % duplicates[0])
    return vocab


def from_file(path: str) -> Vocabulary:
    with open(path) as fh:
        text = fh.read()
    try:
        raw = json.loads(_strip_comments(text))
    except json.JSONDecodeError as exc:
        raise VocabularyError("%s is not valid JSON: %s" % (path, exc))
    try:
        return from_dict(raw)
    except VocabularyError as exc:
        raise VocabularyError("%s: %s" % (path, exc))
