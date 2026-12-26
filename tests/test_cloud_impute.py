"""Cloud Impute gives what Orange's Impute gives on the full table: every method, as
the default and for single columns, on every kind of column, with the same choices and
messages in the window. Its columns take what was learned to other data, and what was
learned stays on the machine until a model or a table is downloaded. Fitted again, the
columns are the same."""

import threading
import time
from unittest.mock import patch

import numpy as np
import pytest
from AnyQt.QtCore import QDateTime, QItemSelectionModel
from Orange.classification import LogisticRegressionLearner, TreeLearner
from Orange.data import ContinuousVariable, Domain, Table, TimeVariable
from Orange.data import filter as data_filter
from Orange.preprocess import impute as orange_impute
from Orange.projection import PCA
from Orange.widgets.data.owimpute import DisplayMethodRole, OWImpute, StateRole
from step_widgets import StepWidgetTest, TransformTest, small_table

from orangecontrib.cloud.protocol.errors import RecipeError
from orangecontrib.cloud.protocol.pickles import dumps, dumps_light, is_light, loads, stable_digest
from orangecontrib.cloud.protocol.recipes import impute, learned
from orangecontrib.cloud.protocol.recipes.impute import ImputeColumns, Method
from orangecontrib.cloud.server.ops import derive
from orangecontrib.cloud.widgets.owclouddownload import OWCloudDownload
from orangecontrib.cloud.widgets.owcloudimpute import OWCloudImpute
from orangecontrib.cloud.widgets.owcloudlearner import OWCloudLearner
from orangecontrib.cloud.widgets.owcloudpredictions import OWCloudPredictions

SELECT = QItemSelectionModel.SelectionFlag.Select


def table_with_missing(n_rows=400, seed=0, infinity=np.inf, in_z=False):
    """The small table with a target that has missing values too, and with some in the
    column ``z`` if asked."""
    table = small_table(n_rows, seed, infinity)
    rng = np.random.default_rng(seed + 1)
    with table.unlocked(table.X, table.Y):
        table.Y[rng.random(n_rows) < 0.2] = np.nan
        if in_z:
            table.X[rng.random(n_rows) < 0.2, 1] = np.nan
    return table


def described(domain):
    parts = (domain.attributes, domain.class_vars, domain.metas)
    return [[(type(v), v.name, getattr(v, "values", None)) for v in part] for part in parts]


def select(w, *names):
    """Select columns in the list, in our widget or in Orange's."""
    w.varview.clearSelection()
    for row, var in enumerate(w.varmodel):
        if var.name in names:
            w.varview.selectionModel().select(w.varmodel.index(row), SELECT)


def choose(default=None, value=None, columns=None):
    """Clicks on the default method and on methods of single columns."""

    def configure(w):
        if default is not None:
            w.default_button_group.button(default).click()
        if value is not None:
            w.numeric_value_widget.setValue(value)
            w.numeric_value_widget.editingFinished.emit()
        for name, method in (columns or {}).items():
            select(w, name)
            if isinstance(method, tuple):
                method, number = method
                combo = w.value_stack.currentWidget() is w.value_combo
                w.value_combo.setCurrentIndex(number) if combo else w.value_double.setValue(number)
            w.variable_button_group.button(method).click()

    return configure


class TestCloudImpute(TransformTest):
    __test__ = True

    def setUp(self):
        StepWidgetTest.setUp(self)
        self.local = table_with_missing()
        self.cloud = self.upload(self.local)

    def assert_same(self, cloud, local):
        got = self.rows(cloud)
        assert described(got.domain) == described(cloud.domain) == described(local.domain)
        assert len(got) == len(local) and cloud.ref.n_rows in (None, len(local))
        np.testing.assert_array_equal(got.X, local.X)
        np.testing.assert_array_equal(got.Y, local.Y)
        np.testing.assert_array_equal(got.metas.astype(str), local.metas.astype(str))

    def test_methods(self):
        """Each method as the default one, and for each column. No values are missing
        after it, but the categories without a fixed value."""
        fixed = {"x": (7, 2.5), "z": (7, -1), "day": (7, 60), "end": (7, 0), "kind": (7, 1),
                 "y": (7, 1)}  # fmt: skip
        for method in set(Method) - {Method.AS_DEFAULT, Method.RANDOM}:
            left = method == Method.LEAVE
            with self.subTest(default=method):
                w, orange = self.both(OWCloudImpute, OWImpute, choose(method, 1.5))
                assert self.messages(w) == self.messages(orange) == set()
                assert np.isnan(self.rows(w.output).X[:, :4]).any() == left
            columns = {var.name: method for var in self.local.domain.variables}
            columns = fixed if method == Method.FIXED else columns
            with self.subTest(columns=method):
                w, orange = self.both(OWCloudImpute, OWImpute, choose(columns=columns))
                result = self.rows(w.output)
                assert (np.isnan(result.X).any() or np.isnan(result.Y).any()) == left

    def test_mixed(self):
        """A method for each column, with rows that are removed: the others still learn
        from these."""
        columns = {"x": Method.DROP, "day": Method.AVERAGE, "end": Method.AS_DEFAULT,
                   "kind": Method.AS_VALUE, "y": Method.MODEL}  # fmt: skip
        w, _ = self.both(OWCloudImpute, OWImpute, choose(Method.AS_VALUE, columns=columns))
        names = [var.name for var in w.output.domain.variables]
        assert names == ["x", "z", "z_def", "day", "end", "end_def", "kind", "y"]
        assert len(self.rows(w.output)) == 400 - np.isnan(self.local.X[:, 0]).sum()

    def test_learner(self):
        """A learner makes the model-based method the default one. Columns that it isn't
        for are left out, with Orange's message."""
        local = table_with_missing(infinity=2.5)  # scikit-learn takes no infinity
        cloud = self.upload(local)
        for learner, left_out in ((TreeLearner(max_depth=3), 0), (LogisticRegressionLearner(), 4)):
            found = []
            for cls, data in ((OWCloudImpute, cloud), (OWImpute, local)):
                w, (out,) = self.run_widget(cls, data, {"learner": learner})
                assert w.default_button_group.checkedId() == Method.MODEL
                text = w.default_button_group.button(Method.MODEL).text()
                assert text == f"Model-based imputer ({learner.name})"
                found.append((w, out))
            (w, out), (orange, expected) = found
            self.assert_same(out, expected)
            if left_out:
                names = "'x', 'z', 'day', 'end'"  # Orange names only the last one
                assert self.messages(w) == {f"Default method can not handle {names}"}
                assert self.messages(orange) == {"Default method can not handle 'end'"}
                assert [var.name for var in out.domain.attributes] == ["kind"]
        # Without a learner, the method stays, with Orange's tree.
        self.send_signal(w.Inputs.learner, None, widget=w)
        self.wait_until_finished(w)
        assert w._default_method_index == Method.MODEL and not self.messages(w)
        button = w.variable_button_group.button(Method.MODEL)
        assert button.text() == "Model-based imputer (simple tree)"

    def test_random(self):
        """The same values again: in a workflow opened again, for data that arrives
        again, and for these rows in another table; others when the user applies it."""
        w, _ = self.run_widget(OWCloudImpute, self.cloud, _default_method_index=5)
        first = self.rows(w.output)
        assert not np.isnan(first.X).any() and not np.isnan(first.Y).any()
        _, (again,) = self.reopened(w, self.cloud)
        np.testing.assert_array_equal(self.rows(again).X, first.X)
        assert again.domain == w.output.domain
        part = data_filter.IsDefined([self.cloud.domain["x"]])(self.cloud)
        self.send_signal(w.Inputs.data, part, widget=w)
        self.wait_until_finished(w)
        w.commit.now()
        self.wait_until_finished(w)
        others = self.rows(w.output)
        assert 0 < len(others) < len(first)
        kept = np.isin(first.ids, others.ids)
        assert not np.array_equal(others.X, first.X[kept])

    def test_messages(self):
        """A column without any values has no average and no values to draw from. The
        first is a warning of ours, the second Orange's error."""
        table = self.local.copy()
        with table.unlocked(table.X):
            table.X[:, 2] = np.nan
        cloud = self.upload(table)
        for method in (Method.AVERAGE, Method.RANDOM):
            found = [
                self.run_widget(cls, data, _default_method_index=int(method))
                for cls, data in ((OWCloudImpute, cloud), (OWImpute, table))
            ]
            (w, (out,)), (orange, (expected,)) = found
            if method == Method.AVERAGE:
                self.assert_same(out, expected)
                (message,) = self.messages(w)
                assert message.startswith("Some values of 'day' are still missing")
            else:
                assert out is None and expected is None
                assert self.messages(orange) == {"Imputation failed for 'day'"}
                (message,) = self.messages(w)
                assert message.startswith("Imputation failed for 'day': ")
        sparse = Table("iris")[::3].to_sparse()
        cloud = self.upload(sparse)
        for method in (Method.MODEL, Method.AVERAGE):
            w, (out,) = self.run_widget(OWCloudImpute, cloud, _default_method_index=int(method))
            orange, (expected,) = self.run_widget(
                OWImpute, sparse, _default_method_index=int(method)
            )
            assert self.messages(w) == self.messages(orange)
            assert bool(self.messages(w)) == (method == Method.MODEL)
            assert described(out.domain) == described(expected.domain)
            np.testing.assert_array_equal(
                self.rows(out).X.toarray() if out.domain.attributes else [],
                expected.X.toarray() if expected.domain.attributes else [],
            )

    def test_window(self):
        """The list, the buttons and the values follow Orange's in random clicks. The
        settings are plain values, and a workflow opened again has them."""
        w, _ = self.run_widget(OWCloudImpute, self.cloud, autocommit=False)
        orange, _ = self.run_widget(OWImpute, self.local, autocommit=False)
        rng, names = np.random.default_rng(0), [var.name for var in self.local.domain.variables]
        for _ in range(60):
            chosen = rng.choice(names, rng.integers(1, 4), replace=False)
            method, default = int(rng.integers(0, 8)), int(rng.integers(1, 8))
            number, reset = float(rng.integers(0, 3)), rng.random() < 0.1
            for widget in (w, orange):
                select(widget, *chosen)
                widget.variable_button_group.button(method).click()
                if len(chosen) == 1 and widget.value_stack.currentWidget() is widget.value_combo:
                    widget.value_combo.setCurrentIndex(int(number))
                    widget.value_combo.activated.emit(int(number))
                elif widget.value_stack.isEnabled() and number:
                    widget.value_double.setValue(number)
                    widget.value_double.editingFinished.emit()
                widget.default_button_group.button(default).click()
                if reset:
                    widget.reset_button.click()
            states, texts = [], []
            for widget in (w, orange):
                rows = [widget.varmodel.index(i) for i in range(len(names))]
                states.append([row.data(StateRole) for row in rows])
                methods = [row.data(DisplayMethodRole) for row in rows]
                texts.append([
                    m.format_variable(v) for m, v in zip(methods, widget.varmodel, strict=True)
                ])  # fmt: skip
                group = widget.variable_button_group
                states.append([(b.isEnabled(), b.isChecked()) for b in group.buttons()])
                states.append((widget.value_stack.isEnabled(), widget.value_stack.currentIndex()))
                states.append(widget.numeric_value_widget.isEnabled())
            assert states[:4] == states[4:] and texts[0] == texts[1]
        w.commit.now()
        self.wait_until_finished(w)
        other, (out,) = self.reopened(w, self.cloud)
        assert other._states() == w._states() != {}
        assert described(out.domain) == described(w.output.domain)
        np.testing.assert_array_equal(self.rows(out).X, self.rows(w.output).X)
        other.send_report()

    def test_fixed_time(self):
        """The time that the user enters is the one that the table shows."""
        w, _ = self.run_widget(OWCloudImpute, self.cloud, _default_method_index=7)
        assert w.time_widget.dateTime().toString("yyyy-MM-dd hh:mm") == "1970-01-01 00:00"
        w.time_widget.set_datetime(QDateTime.fromString("2020-07-01 12:30", "yyyy-MM-dd hh:mm"))
        self.wait_until_finished(w)
        row = int(np.flatnonzero(np.isnan(self.local.X[:, 2]))[0])
        shown = TimeVariable("shown", have_date=True, have_time=True)
        text = shown.repr_val(self.rows(w.output).X[row, 2])
        assert text == "2020-07-01 12:30:00"

    def test_other_data(self):
        """A model trained on the imputed table fills in the missing values of other
        data with what was learned, as Orange's: in Cloud Predictions, and here after
        Download model or Cloud Download. The columns don't have it before. (The target
        is left: a model for an imputed one isn't for the other data's, as in Orange.)"""
        other = table_with_missing(300, seed=5, in_z=True)
        cloud_other = self.upload(other)
        for method in (Method.AVERAGE, Method.AS_VALUE, Method.MODEL):
            clicks = choose(method, columns={"y": Method.LEAVE})
            w, orange = self.both(OWCloudImpute, OWImpute, clicks)
            learner = TreeLearner(max_depth=5)
            expected = learner(self.outputs(orange)[0])(other)
            trained, (model, _) = self.run_widget(OWCloudLearner, w.output, {"learner": learner})
            trained.download()
            self.wait_until_finished(trained)
            np.testing.assert_array_equal(trained.local_model(other), expected)
            predictions = self.create_widget(OWCloudPredictions)
            self.send_signal(predictions.Inputs.data, cloud_other, widget=predictions)
            self.send_signal(predictions.Inputs.predictors, model, 0, widget=predictions)
            self.wait_until_finished(predictions)
            (predicted, *_) = self.outputs(predictions)
            np.testing.assert_array_equal(self.rows(predicted).get_column("tree"), expected)

            _, (downloaded,) = self.run_widget(OWCloudDownload, w.output)
            assert downloaded.domain == w.output.domain and not is_light(downloaded.domain)
            np.testing.assert_array_equal(learner(downloaded)(other), expected)
            assert is_light(w.output.domain) == (method == Method.MODEL)
        with pytest.raises(ValueError, match="'x' was learned on the cloud machine"):
            other.transform(w.output.domain)


# --------------------------------------------------------------------------
# The recipe


def test_random_values():
    """With the same random numbers, Orange's method draws the same values. Ours
    depend only on the seed, the column and the row, and are as frequent as the
    column's own."""
    table = table_with_missing(3000)
    numbers = np.random.RandomState(5)
    with patch.object(impute, "row_numbers", lambda _, ids: numbers.random_sample(len(ids))):
        ours = ImputeColumns((Method.RANDOM, ()))(table)
    method = orange_impute.Random()
    attributes = [method(table, var) for var in table.domain.attributes]
    domain = Domain(attributes, method(table, table.domain.class_var), table.domain.metas)
    np.random.seed(5)
    expected = table.transform(domain)
    np.testing.assert_array_equal(ours.X, expected.X)
    np.testing.assert_array_equal(ours.Y, expected.Y)

    table = table_with_missing(60_000)  # Orange converts 5,000 rows at a time
    result = ImputeColumns((Method.RANDOM, ()), seed=1)(table)
    np.testing.assert_array_equal(table[7::3].transform(result.domain).X, result.X[7::3])
    for i in (0, 4):
        missing = np.isnan(table.X[:, i])
        values, known = np.unique(table.X[~missing, i], return_counts=True)
        _, drawn = np.unique(result.X[missing, i], return_counts=True)
        shares = known / known.sum()
        chi_square = np.sum((drawn - shares * missing.sum()) ** 2 / (shares * missing.sum()))
        assert chi_square < 13.8  # exceeded once in a thousand draws, with 2 degrees of freedom
        assert len(values) == 3
    both = np.isnan(table.X[:, 2]) & np.isnan(table.X[:, 3])
    day, end = result.X[both, 2] > 0, result.X[both, 3] > 0
    assert abs(np.corrcoef(day, end)[0, 1]) < 4 / np.sqrt(both.sum())
    other = ImputeColumns((Method.RANDOM, ()), seed=2)(table)
    assert not np.array_equal(other.X, result.X)


def test_learned_formulas():
    """What a model learned is in the machine's columns only, without the data. Fitted
    again, also side by side, they equal the ones before; other ones don't."""
    table = table_with_missing(2000)
    before = dumps(table)
    step = ImputeColumns((Method.MODEL, ()))
    first, second = step(table), step(table, at_once=4)
    assert first.domain == second.domain and hash(first.domain[0]) == hash(second.domain[0])
    np.testing.assert_array_equal(first.X, second.X)
    np.testing.assert_array_equal(table.transform(first.domain).X, first.X)
    part = step(table[:1900])
    assert part.domain[0] != first.domain[0]
    assert dumps(table) == before
    full, light = dumps(first.domain), dumps_light(first.domain)
    assert len(light) < 5000 < len(full) < 1_000_000
    assert loads(light) == loads(full) == first.domain
    assert is_light(loads(light)) and not is_light(loads(full))
    assert first.domain[0].compute_value.formula.model.original_data is None

    row = table[int(np.flatnonzero(np.isnan(table.X[:, 0]))[0])]
    assert float(first.domain[0].compute_value(row)) == first.X[table.ids == row.id, 0]

    # Principal components equal only themselves, so the models refer to the table's.
    components = PCA(n_components=2)(Table("iris"))(Table("iris"))
    with components.unlocked(components.X):
        components.X[::5, 0] = np.nan
    result = step(components)
    assert not np.isnan(result.X).any()
    np.testing.assert_array_equal(components.transform(result.domain).X, result.X)

    # Orange's tree has any values where a node uses none, so equal ones could differ.
    fitted = [orange_impute.Model(impute.default_learner())(table, table.domain[1]) for _ in "ab"]
    trees = [var.compute_value.model.node for var in fitted]
    leaf = trees[0]
    while leaf.contents.children_size:
        leaf = leaf.contents.children[0]
    leaf.contents.split, leaf.contents.split_attr = 1.5, 7
    contents = [var.compute_value.model.__getstate__()[1] for var in fitted]
    assert stable_digest(contents[0]) != stable_digest(contents[1])
    for tree in trees:
        learned._clear_unused(tree)
    contents = [var.compute_value.model.__getstate__()[1] for var in fitted]
    assert stable_digest(contents[0]) == stable_digest(contents[1])

    # Taken names, no rows, and learners that may be random: their tables stay.
    names = Domain([ContinuousVariable("a"), ContinuousVariable("a_def")])
    data = Table.from_numpy(names, np.array([[1.0, np.nan], [np.nan, 2]]))
    result = ImputeColumns((Method.AS_VALUE, ()))(data)
    assert [v.name for v in result.domain.attributes] == ["a", "a_def (1)", "a_def", "a_def_def"]
    np.testing.assert_array_equal(result.X, [[1, 1, 2, 0], [1, 0, 2, 1]])
    assert step(data[:0]).domain == data.domain
    given = ImputeColumns((Method.MODEL, ()), learner=TreeLearner())
    for recipe, same in ((step, True), (ImputeColumns((Method.RANDOM, ())), True), (given, False)):
        assert derive.repeatable([("preprocess", recipe)], table.domain) is same


def test_models_leave_the_text_alone():
    """A model fills in the missing values from the rows' features, without their metas:
    a process of its own that took rows with their text would get its own copy of it."""
    table, seen = table_with_missing(300), []
    fill = orange_impute.ReplaceUnknownsModel.__call__

    def spy(self, data):
        seen.append(data.domain.metas)
        return fill(self, data)

    expected = ImputeColumns((Method.MODEL, ()))(table)
    with patch.object(orange_impute.ReplaceUnknownsModel, "__call__", spy):
        result = ImputeColumns((Method.MODEL, ()))(table)
    assert len(seen) == len(table.domain.variables) and not any(seen)
    assert len(table.domain.metas) == 3 and result.domain == expected.domain
    np.testing.assert_array_equal(result.X, expected.X)
    np.testing.assert_array_equal(result.metas.astype(str), table.metas.astype(str))


def test_side_by_side():
    """As many models at a time as fit in the memory. A cancelled step starts no other
    one, and neither does one that failed."""
    data = table_with_missing(500)
    step, started = ImputeColumns((Method.MODEL, ())), []
    parts, part_bytes = step.parallel_parts(data)
    assert parts == 6 and part_bytes > 500 * 6 * 8
    for free, at_once in ((part_bytes * 1.5, 1), (part_bytes * 3.5, 3), (10**9, 4)):
        with (
            patch.object(derive, "make_room", return_value=int(free)),
            patch.object(derive, "worker_threads", return_value=4),
            patch.object(ImputeColumns, "__call__", return_value=data) as call,
        ):
            derive._fit(step, data, None, (0, 1))
        assert call.call_args.kwargs == {"at_once": at_once}

    def fit(self, table, var):
        started.append(threading.current_thread().name)
        time.sleep(0.05)
        raise ValueError("no such luck")

    def cancelled(done, n):
        raise InterruptedError

    with patch.object(orange_impute.Model, "__call__", fit):
        with pytest.raises(RecipeError, match="Imputation failed for '.*': no such luck"):
            step(data, at_once=2)
        assert len(started) <= 4
        started.clear()
        with pytest.raises(InterruptedError):
            step(data, cancelled, at_once=2)
        assert len(started) <= 2
