"""
The declarative constraint schema (Phase 2 of the project, extended).

A rule is DATA: a named Constraint object holding a predicate. A schema is a
list of such rules for one pipeline. The checker is generic - it loops over
the rules and never needs to know which pipeline it is looking at.

predicate(config) -> True  means the config is ALLOWED under this rule
predicate(config) -> False means the config VIOLATES the rule

No Optuna in this file on purpose: the schema can be unit-tested alone.
"""
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Tuple


@dataclass(frozen=True)
class Constraint:
    name: str
    description: str
    predicate: Callable[[Dict[str, Any]], bool]
    # Teaching metadata (does not affect checking):
    #   cross-step   - two different pipeline steps must agree
    #   categorical  - a lookup of banned combinations
    #   ceiling      - a value must stay under a limit computed from the data
    kind: str = "cross-step"
    # What happens in scikit-learn if the rule is broken and nobody checks:
    #   "error"  - an exception is raised (after paying for some work)
    #   "silent" - scikit-learn clips/ignores the value with only a warning
    failure_mode: str = "error"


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
        """Copy of this schema with one rule's predicate swapped (used for the
        'inject a buggy rule' self-test in the app)."""
        new = []
        for c in self.constraints:
            if c.name == name:
                c = replace(c, predicate=predicate, description=c.description + note)
            new.append(c)
        return CompatibilitySchema(self.pipeline_name, new)

    def table(self) -> List[Dict[str, str]]:
        return [
            {"rule": c.name, "kind": c.kind, "if broken, sklearn...": c.failure_mode,
             "meaning": c.description}
            for c in self.constraints
        ]

    def __len__(self):
        return len(self.constraints)
