"""Cloud Distance Transformation gives the distances that Orange's widget does, for each choice
of its options, and the viewers take what comes out."""

from itertools import product
from unittest.mock import patch

import numpy as np
import pytest
from Orange.misc import DistMatrix
from Orange.widgets.unsupervised.owdistancetransformation import OWDistanceTransformation
from test_cloud_distance_matrix_and_map import DistancesTest

from orangecontrib.cloud.client.errors import CloudNotFoundError
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.server.ops import distance_transform
from orangecontrib.cloud.server.ops.distance_transform import transform_distances_operation
from orangecontrib.cloud.server.worker import JobContext, OperationError, WorkerStore
from orangecontrib.cloud.widgets import owclouddistancemap
from orangecontrib.cloud.widgets.owclouddistancemap import OWCloudDistanceMap
from orangecontrib.cloud.widgets.owclouddistancematrix import OWCloudDistanceMatrix
from orangecontrib.cloud.widgets.owclouddistances import EUCLIDEAN, PEARSON
from orangecontrib.cloud.widgets.owclouddistancetransformation import (
    INVERSIONS,
    NORMALIZATIONS,
    OWCloudDistanceTransformation,
)
from orangecontrib.cloud.widgets.owcloudhierarchicalclustering import OWCloudHierarchicalClustering

RECIPROCAL = 4


class TestCloudDistanceTransformation(DistancesTest):
    __test__ = True

    def transform(self, distances, **settings):
        """The widget after it got the distances, and what it sent."""
        w = self.create_widget(OWCloudDistanceTransformation, stored_settings=settings)
        self.send_signal(w.Inputs.distances, distances, widget=w)
        self.wait_until_finished(w, timeout=60000)
        return w, self.get_output(w.Outputs.distances, widget=w)

    def choose(self, w, name, index):
        getattr(w.controls, name).buttons[index].click()
        self.wait_until_finished(w, timeout=60000)
        return self.get_output(w.Outputs.distances, widget=w)

    def test_same_as_orange(self):
        names = [choice.text for choice in (*NORMALIZATIONS, *INVERSIONS)]
        options = OWDistanceTransformation.normalization_options
        assert names == [
            name for name, _ in (*options, *OWDistanceTransformation.inversion_options)
        ]
        for metric, axis in ((EUCLIDEAN, 0), (PEARSON, 1)):
            distances, matrix = self.both_distances(metric, axis)
            w, _ = self.transform(distances)
            orange = self.create_widget(OWDistanceTransformation)
            self.send_signal(orange.Inputs.distances, matrix, widget=orange)
            for normalization, inversion in product(range(4), range(5)):
                self.choose(w, "normalization_method", normalization)
                new = self.choose(w, "inversion_method", inversion)
                orange.normalization_method, orange.inversion_method = normalization, inversion
                with np.errstate(divide="ignore"):
                    orange.commit.now()
                expected = self.get_output(orange.Outputs.distances, widget=orange)
                got = new.download(self.client)
                np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12)
                assert (new.axis, new.labels, new.table) == (
                    distances.axis, distances.labels, distances.table
                )  # fmt: skip
                assert w.Warning.infinite.is_shown() == bool(np.isinf(expected).any())
                assert w.settingsHandler.pack_data(w)["inversion_method"] == inversion

    def test_input_goes_on(self):
        """Without a change no job runs, and the matrix of the input is never deleted."""
        distances, matrix = self.both_distances()
        with patch.object(type(self.client), "submit_job", side_effect=AssertionError):
            w, new = self.transform(distances)
        assert new is distances
        first = self.choose(w, "inversion_method", 1)
        assert first.object_id != distances.object_id and "(-X)" in str(first)
        assert self.choose(w, "inversion_method", 0) is distances
        self.choose(w, "inversion_method", 2)
        for there in (distances, w.output):
            self.client.object_info(there.object_id)
        with pytest.raises(CloudNotFoundError):
            self.client.object_info(first.object_id)

        w.send_report()
        self.client.delete_object(distances.object_id)
        assert self.choose(w, "inversion_method", 3) is None
        (message,) = self.messages(w)
        assert "no longer available" in message

    def test_other_settings_after_apply(self):
        """The warning is about the run, not about what the user chooses meanwhile."""
        distances, _ = self.both_distances()
        w, _ = self.transform(distances, autocommit=False)
        w.controls.inversion_method.buttons[RECIPROCAL].click()
        w.commit.now()
        w.controls.inversion_method.buttons[1].click()
        assert w.task is not None
        self.wait_until_finished(w, timeout=60000)
        assert w.Warning.infinite.is_shown() and not w.Warning.still_infinite.is_shown()

    def test_connection_lost(self):
        """The distances of other settings aren't sent, and the widget goes on by itself."""
        distances, matrix = self.both_distances()
        w, _ = self.transform(distances, inversion_method=1)
        self.disconnect()
        assert self.choose(w, "inversion_method", 2) is None and w.Error.not_connected.is_shown()
        self.reconnect(w)
        new = self.get_output(w.Outputs.distances, widget=w)
        np.testing.assert_allclose(new.download(self.session.client), 1 - matrix)
        assert not self.messages(w)

    def test_too_large(self):
        distances, _ = self.both_distances()
        info = self.client.info().model_copy(update={"memory_free_bytes": 9000})
        with patch.object(type(self.client), "info", return_value=info):
            w, new = self.transform(distances, inversion_method=1)
        assert new is None and "are a second matrix of" in "".join(self.messages(w))

    def test_viewers(self):
        """Cloud Distance Matrix shows infinite and negative distances. A picture and a
        clustering of infinite ones are refused."""
        distances, matrix = self.both_distances()
        _, infinite = self.transform(distances, inversion_method=RECIPROCAL)
        w = self.show(OWCloudDistanceMatrix, infinite)
        assert not self.messages(w) and w.model.index(0, 0).data() == np.inf
        assert w.model.index(0, 1).data() == pytest.approx(1 / matrix[0, 1])
        (message,) = self.messages(self.show(OWCloudDistanceMap, infinite))
        assert message.startswith("Some distances are infinite")
        (message,) = self.messages(self.show(OWCloudHierarchicalClustering, infinite))
        assert "infinite" in message

        _, negative = self.transform(distances, inversion_method=1)
        for cls in (OWCloudDistanceMatrix, OWCloudDistanceMap):
            assert not self.messages(self.show(cls, negative))
        _, below = self.transform(distances, normalization_method=3, inversion_method=1)
        with patch.object(owclouddistancemap, "MOST_DRAWN", 25):
            w = self.show(OWCloudDistanceMap, below)
        cells = w.view.image.image
        assert cells.max() < 0 and list(w.view.image.levels) == [cells.min(), 0]
        assert "from the least average, -" in "".join(map(str, w.Information.active))
        (message,) = self.messages(self.show(OWCloudHierarchicalClustering, negative))
        assert message.startswith("Some distances are negative")


def transform(matrix, **params):
    """The matrix that the job makes, and its values."""
    store = WorkerStore()
    store.objects["d"] = matrix
    ctx = JobContext("j", "transform_distances", {"distances": "d"}, params, {}, store)
    values = transform_distances_operation(ctx)
    return store.objects[ctx.objects["distances"].id], values


def test_blocks_and_missing_distances():
    """The least and the largest are those of all blocks, but for missing distances."""
    matrix = np.random.default_rng(0).normal(size=(50, 50))
    matrix[7, 3], matrix[41, 2], matrix[20, 20] = 30, -40, np.nan
    with patch.object(distance_transform, "CELLS_AT_ONCE", 200):
        new, values = transform(
            DistMatrix(matrix, axis=0), normalization="unit", inversion="largest_minus"
        )
    np.testing.assert_allclose(new, 1 - (matrix + 40) / 70, atol=1e-15)
    assert (values["infinite"], values["missing"], new.axis) == (0, 1, 0)
    same, _ = transform(DistMatrix(np.full((3, 3), 5.0)), normalization="unit")
    assert (same == 1).all()  # as Orange's scale


def test_refused():
    matrix = DistMatrix(np.zeros((9, 9)))
    with (
        patch.object(distance_transform, "make_room", lambda ctx, needed: needed - 1),
        pytest.raises(OperationError, match="are a second matrix of") as e,
    ):
        transform(matrix, inversion="negative")
    assert e.value.code == ErrorCode.PAYLOAD_TOO_LARGE
    with pytest.raises(OperationError) as e:
        transform(matrix, inversion="other")
    assert e.value.code == ErrorCode.BAD_REQUEST
