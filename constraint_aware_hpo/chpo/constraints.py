"""
The declarative constraint schema (Phase 2 of the project, extended).

A rule is DATA: a named Constraint object holding a predicate. A schema is a
list of such rules for one pipeline. The checker is generic - it loops over
the rules and never needs to know which pipeline it is looking at.

predicate(config) -> True  means the config is ALLOWED under this rule
predicate(config) -> False means the config VIOLATES the rule
"""
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Tuple


@dataclass(frozen=True)
class Constraint:
    name: str
    description: str
    predicate: Callable[[Dict[str, Any]], bool]
    kind: str = "cross-step"          # cross-step | categorical | ceiling
    failure_mode: str = "error"       # error = sklearn crashes, silent = sklearn only warns


class CompatibilitySchema:
    def __init__(self, pipeline_name: str, constraints: List[Constraint]):
        self.pipeline_name = pipeline_name
        self.constraints = list(constraints)

    def is_valid(self, config: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Return (True, []) or (False, [names of EVERY violated rule])."""
        violated = [c.name for c in self.constraints if not c.predicate(config)]
        return (len(violated) == 0, violated)

    def explain(self, config: Dict[str, Any]) -> List[str]:
        return [c.description for c in self.constraints if not c.predicate(config)]

    def with_rule_replaced(self, name: str, predicate, note: str = "") -> "CompatibilitySchema":
        new = [replace(c, predicate=predicate, description=c.description + note) if c.name == name else c
               for c in self.constraints]
        return CompatibilitySchema(self.pipeline_name, new)

    def __len__(self):
        return len(self.constraints)
