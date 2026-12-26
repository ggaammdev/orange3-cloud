"""CN2 Rule Induction's learner and model on the machine, without Qt.

CN2 Rule Induction's learner is ``CustomRuleLearner``, which makes a
``CustomRuleClassifier``. Both are in Orange's widget module
``Orange.widgets.model.owrules``, which imports Qt, and the machine has no Qt. So
:mod:`orangecontrib.cloud.protocol` pickles them by name, and on the machine these
stand-ins take their place. They find the same rules, with the same code of
``Orange.classification.rules`` (adapted from Orange 3.41, GPL-3.0-or-later; the same in
3.39 but for one more option there), and pickle as Orange's classes again, so CN2 Rule
Viewer gets Orange's own model.

* **Memory.** Orange's rules keep a mark for each row, and so do the up to five shorter
  rules that each comes from: 3 GB for 100,000 rows with 20,000 rules, and nothing uses them
  after the training. The stand-in drops them as soon as it can, so its model has only what
  predicts and what CN2 Rule Viewer shows.
* **Languages.** Orange keeps the learner's settings as words in the language of the user's
  Orange, such as "urejena" for "ordered". The machine's Orange speaks English, so
  :func:`means` looks a word up in all languages that Orange has.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import Orange
from Orange.classification.rules import _RuleClassifier, _RuleLearner, get_dist

from orangecontrib.cloud.protocol.pickles import SUBSTITUTES

__all__ = ["RuleClassifier", "RuleLearner", "means", "register"]

_MODULE = "Orange.widgets.model.owrules"


@cache
def _in_all_languages(word: str) -> frozenset[str]:
    """Orange's own ``word`` and its translations. Each language has a file with all of
    Orange's texts, in the same order."""
    folder = Path(Orange.__file__).parent / "i18n"
    texts = {file.stem: json.loads(file.read_text("utf-8")) for file in folder.glob("*.json")}
    places = [i for i, text in enumerate(texts.get("English", ())) if text == word]
    return frozenset([word, *(t[i] for t in texts.values() for i in places if i < len(t))])


def means(setting: str, word: str) -> bool:
    """Whether a learner's ``setting``, in any language of Orange, is the English ``word``."""
    return setting in _in_all_languages(word)


class RuleClassifier(_RuleClassifier):
    """The rules of CN2 Rule Induction, which predict as Orange's do."""

    orange_class = f"{_MODULE}.CustomRuleClassifier"

    def __init__(self, domain: Any, rule_list: list[Any], params: Mapping[str, Any]):
        super().__init__(domain, rule_list)
        self.params = params

    def predict(self, X: Any) -> Any:
        """The probabilities of the classes for each row."""
        in_order = means(self.rule_ordering, "ordered")
        if in_order and means(self.covering_algorithm, "exclusive"):
            return self.ordered_predict(X)
        return self.unordered_predict(X)


class RuleLearner(_RuleLearner):
    """CN2 Rule Induction's learner. It is only made from a pickle of Orange's, which has all
    of its settings."""

    orange_class = f"{_MODULE}.CustomRuleLearner"
    #: Orange's class has one too. Without it, a name that the user gave wouldn't count.
    name = "Custom rule inducer"
    __returns__ = RuleClassifier

    def set_progress_advance_callback(self, f: Any) -> None:
        """Have ``f`` called after each rule, with the share of the rows that it covers."""
        self.progress_advance_callback = f

    def find_rules_and_measure_progress(
        self, data: Any, target_class: int | None, progress_amount: float
    ) -> list[Any]:
        """One rule after the other for the class, or for all of them (``None``), until no
        rows are left or no rule is good enough."""
        X, Y, domain = data.X, data.Y.astype(int), data.domain
        W = np.copy(data.W) if data.has_weights() else None
        exclusive = means(self.covering_algorithm, "exclusive")
        initial = get_dist(Y, W, domain)
        rules: list[Any] = []
        while not self.data_stopping(X, Y, W, target_class, domain):
            before = get_dist(Y, W, domain)
            rule = self.rule_finder(X, Y, W, target_class, self.base_rules, domain, initial, rules)
            if rule is None or self.rule_stopping(rule):
                break
            X, Y, W = self.cover_and_remove(X, Y, W, rule)
            rules.append(rule)
            rule.parent_rule = None
            if exclusive:  # the next rules have fewer rows, so none can be equal to this one
                rule.covered_examples = None
            if self.progress_advance_callback is not None:
                covered = before - get_dist(Y, W, domain)
                share = (
                    covered[target_class] / initial[target_class]
                    if target_class is not None
                    else covered.sum() / initial.sum()
                )
                self.progress_advance_callback(share * progress_amount)
        return rules

    def fit_storage(self, data: Any) -> RuleClassifier:
        """The rules for ``data``, and last the one for all other rows."""
        if means(self.rule_ordering, "ordered"):
            rules = self.find_rules_and_measure_progress(data, None, 1)
            weighted = means(self.covering_algorithm, "weighted")
            with_default = not rules or rules[-1].length > 0 or weighted
        else:
            classes = len(data.domain.class_var.values)
            rules = [
                rule
                for value in range(classes)
                for rule in self.find_rules_and_measure_progress(data, value, 1 / classes)
            ]
            with_default = True
        if with_default:
            weights = data.W if data.has_weights() else None
            Y = data.Y.astype(int)
            rules.append(self.generate_default_rule(data.X, Y, weights, data.domain))
        for rule in rules:
            rule.covered_examples = None
        model = RuleClassifier(data.domain, rules, self.params)
        model.rule_ordering = self.rule_ordering
        model.covering_algorithm = self.covering_algorithm
        return model


def register() -> None:
    """Make :mod:`orangecontrib.cloud.protocol` use the stand-ins where Orange's
    widget module can't be imported."""
    for cls in (RuleClassifier, RuleLearner):
        SUBSTITUTES[cls.orange_class] = cls


register()
