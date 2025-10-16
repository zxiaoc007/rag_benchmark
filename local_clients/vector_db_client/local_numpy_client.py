from collections.abc import Iterable
from typing import Any
from typing import Callable
from typing import Generic
from typing import cast

import numpy as np
from numpy.typing import NDArray

from .base_client import BaseVectorDBClient
from .base_client import IdType
from .base_client import PayloadType
from .typing import Numeric
from .typing import ScalarOrArray
from .typing import ScalarOrArraySet
from .utils import ensure_1d
from .utils import ensure_2d
from .utils import pre_allocate_and_append


class LocalNumpyVectorDBClient(BaseVectorDBClient[IdType, PayloadType], Generic[IdType, PayloadType]):
    def __init__(
        self,
        similarity_func: Callable[
            [NDArray[np.number[Any]], NDArray[np.number[Any]]],  # input type (2 vector arrays)
            NDArray[np.number[Any]],  # output type (array of similarity scores)
        ] = np.inner,
        pre_alloc_memory: bool = True,
    ):
        """
        Simple in-memory VectorDB that uses ``numpy`` arrays for storing vectors and data.

        Args:
            similarity_func: a function that takes two arrays of vectors and returns a similarity scores for each pair
                (the higher the score, the closer the vectors).

                If not provided, a dot product is used.

            pre_alloc_memory: pre-allocate memory on inserts.

                If ``True``, ``add()`` operations will double allocated memory until it can fit the desired data.
                This leads to more memory allocated than is required to hold the data (up to 2x),
                but provides significant speedups for repeated ``add()`` operations.

                If ``False``, every ``add()`` operation will re-allocate memory to exactly fit the desired data,
                and copy original data into new memory along with added records.
                This leads to a significant overhead when ``add()`` is performed. E.g. even adding just 1 record
                to a database with 1M records will lead to (1M + 1) records being copied.
        """
        self.similarity_func = similarity_func
        self._size: int = 0  # data size
        self._vectors: NDArray[np.number[Any]] | None = None
        self._ids: NDArray[IdType] | None = None
        self._payloads: NDArray[PayloadType] | None = None
        self.pre_alloc_memory: bool = pre_alloc_memory
        # cached indices of ids to make them sorted;
        # used to speed up subsequent get() operations
        self._id_sort_order: NDArray[np.intp] | None = None

    @property
    def vectors(self) -> NDArray[np.number[Any]] | None:
        if self._vectors is None:
            return None
        else:
            return self._vectors[: self._size]

    @property
    def ids(self) -> NDArray[IdType] | None:
        if self._ids is None:
            return None
        else:
            return self._ids[: self._size]

    @property
    def payloads(self) -> NDArray[PayloadType] | None:
        if self._payloads is None:
            return None
        else:
            return self._payloads[: self._size]

    def _id_to_idx_set(self, ids: Iterable[IdType]) -> NDArray[np.int_]:
        """
        Get positional indices of specified ``ids``, and return indices of all found elements as a set
        (in arbitrary order).

        The output will be in random order and without repeated elements.
        It will also exclude any ids that don't exist in the database.

        Args:
            ids: an array of arbitrary dimensions representing ids to find.
                Any ids that don't exist in the database will be skipped without errors.

        Returns:
            a 1D array with positional indices corresponding to elements from ``ids``.
        """
        if self.ids is None:
            # uninitialized database - we will return empty array of numbers
            return np.array([])
        else:
            # we need to find positional indices in `self.ids`
            # TODO: THIS IS INEFFICIENT - NEED SOME KIND OF HASH MAP
            idx = np.where(np.isin(self.ids, ids))[0]  # "0" here is the axis
            return idx

    def _id_to_idx(self, ids: NDArray[IdType]) -> NDArray[np.int_]:
        """
        Find indices of the specified ``ids``, and return them in the same shape as ``ids``.

        All specified IDs must exist in the database, otherwise this function will return unexpected results.

        The output will be of the exact shape as ``ids`` and will return one index per requested id in the same
        order, including any repetitions.

        Args:
            ids: an array of arbitrary dimensions representing ids to find.
                All specified IDs must exist in the database, otherwise this function will return unexpected results.

        Returns:
            an array of the same exact dimensions as the input array ``ids`` with positional indices of corresponding
            ids. Repeated ``ids`` will produce repeated indices in the same order as requested.
        """
        if self.ids is None:
            raise ValueError("Database has not been initialized")
        else:
            # TODO: THIS IS INEFFICIENT - NEED SOME KIND OF HASH MAP
            # check for cached sorter
            if self._id_sort_order is None:
                self._id_sort_order = np.argsort(self.ids)
            return self._id_sort_order[np.searchsorted(self.ids, ids, sorter=self._id_sort_order)]

    def _check_ids_exist(self, ids: NDArray[IdType]):
        if self.ids is None and ids.size > 0:
            raise KeyError("Some of the provided IDs do not exist")
        elif self.ids is None:
            # ids is empty, so it's okay
            pass
        else:
            # check IDs against existing custom IDs
            if not np.isin(ids, self.ids, assume_unique=False).all():
                raise KeyError("Some of the provided IDs do not exist")

    def _get(self, ids: NDArray[IdType], check_ids_exist: bool) -> NDArray[PayloadType]:
        if self.payloads is None:
            raise ValueError("Get is not supported for database without payloads")
        if check_ids_exist:
            self._check_ids_exist(ids)
        return self.payloads[self._id_to_idx(ids)]

    def get(self, ids: ScalarOrArray[IdType]) -> NDArray[PayloadType]:
        if not isinstance(ids, np.ndarray):
            ids = cast(NDArray[IdType], np.array(ids))
        # cast is for typechecker only, it doesn't do anything at runtime
        return self._get(ids, check_ids_exist=True)

    def _reshape_inputs(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType] | None,
        payloads: ScalarOrArray[PayloadType] | None,
    ) -> tuple[NDArray[np.number[Any]], NDArray[IdType], NDArray[PayloadType]]:  # vectors, ids, payloads
        if ids is None:
            raise ValueError("IDs are required")
        if payloads is None:
            raise ValueError("Data payloads are required")

        vectors = ensure_2d(vectors)
        ids = ensure_1d(ids)
        payloads = ensure_1d(payloads, allow_higher_dim=True)

        if len(ids) != len(vectors):
            raise ValueError(f"Provided number of ids {len(ids)} does not match number of vectors {len(vectors)}")

        if len(payloads) != len(vectors):
            raise ValueError(
                f"Provided number of payloads {len(payloads)} does not match number of vectors {len(vectors)}"
            )

        return vectors, ids, payloads

    def add(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType] | None = None,
        payloads: ScalarOrArray[PayloadType] | None = None,
    ):
        vectors, ids, payloads = self._reshape_inputs(vectors, ids, payloads)
        # clear cached ID sorting order
        self._id_sort_order = None

        orig_size = self._size

        self._size, self._vectors = pre_allocate_and_append(
            self._vectors, vectors, orig_size=orig_size, pre_allocate_2x=self.pre_alloc_memory, always_copy=True
        )

        _, self._ids = pre_allocate_and_append(
            self._ids, ids, orig_size=orig_size, pre_allocate_2x=self.pre_alloc_memory, always_copy=True
        )

        _, self._payloads = pre_allocate_and_append(
            self._payloads, payloads, orig_size=orig_size, pre_allocate_2x=self.pre_alloc_memory, always_copy=True
        )

    def update(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType],
        payloads: ScalarOrArray[PayloadType] | None = None,
        add_nonexistent: bool = False,
    ):
        vectors, ids, payloads = self._reshape_inputs(vectors, ids, payloads)
        if not add_nonexistent:
            self._check_ids_exist(ids)
        self.delete(ids)
        self.add(vectors, ids, payloads)

    def delete(self, ids: ScalarOrArraySet[IdType]):
        if ids is None:
            raise ValueError("IDs are required")
        idx = self._id_to_idx_set(ids)
        # clear cached ID sorting order
        self._id_sort_order = None

        orig_size = self._size

        # update vectors
        if self._vectors is not None:
            new_vectors = np.delete(self._vectors[:orig_size], idx, axis=0)
            self._size = len(new_vectors)  # setting new size
            if self.pre_alloc_memory:
                # use the view (copy data into the original array)
                self._vectors[: self._size] = new_vectors
            else:
                # assign new array
                self._vectors = new_vectors

        # update ids
        if self._ids is not None:
            new_ids = np.delete(self._ids[:orig_size], idx, axis=0)
            if self.pre_alloc_memory:
                # use the view (copy data into the original array)
                self._ids[: self._size] = new_ids
            else:
                # assign new array
                self._ids = new_ids

        # update payloads
        if self._payloads is not None:
            new_payloads = np.delete(self._payloads[:orig_size], idx, axis=0)
            if self.pre_alloc_memory:
                # use the view (copy data into the original array)
                self._payloads[: self._size] = new_payloads
            else:
                # assign new array
                self._payloads = new_payloads

    def search(
        self,
        query_vectors: ScalarOrArray[Numeric],
        top_k: int,
    ) -> tuple[NDArray[IdType], NDArray[PayloadType], NDArray[np.number[Any]]]:  # ids, payloads, distances
        if self._vectors is None or self._ids is None or self._payloads is None:
            raise ValueError("Cannot do search on uninitialized database")

        if top_k < 0:
            raise ValueError(f"Invalid value for 'top_k': {top_k}. Expecting a non-negative integer")

        query_vectors = ensure_2d(query_vectors)

        if query_vectors.shape[1] != self._vectors.shape[1]:
            raise ValueError(
                f"Invalid shape for 'query_vectors' array: {query_vectors.shape}."
                f" Query vector size {query_vectors.shape[1]} != database vector size {self._vectors.shape[1]}"
            )

        # limit top_k to total number of vectors in the database
        top_k = min(top_k, len(self))

        if len(query_vectors) == 0 or top_k == 0:
            top_k_indices = np.array([], dtype=np.intp).reshape(len(query_vectors), top_k)
            top_distances = np.array([]).reshape(len(query_vectors), top_k)
        else:
            # calculate similarity scores between each query vector and each vector in the database
            sim_scores = self.similarity_func(query_vectors, self.vectors)
            # find top_k in each row
            # this function will find top_k in linear time, but the results will not be sorted
            partitioned = np.argpartition(sim_scores, -top_k, axis=1)
            top_k_indices_unsorted = partitioned[:, -top_k:]
            # now we need to sort top_k from largest to smallest
            top_k_scores = np.take_along_axis(sim_scores, top_k_indices_unsorted, axis=1)
            top_k_scores_sort_order = np.argsort(top_k_scores, axis=1)
            top_k_scores_reverse_sort_order = top_k_scores_sort_order[:, ::-1]
            top_k_indices = np.take_along_axis(top_k_indices_unsorted, top_k_scores_reverse_sort_order, axis=1)
            top_distances = np.take_along_axis(top_k_scores, top_k_scores_reverse_sort_order, axis=1)
        top_ids = self.ids[top_k_indices]
        top_payloads = self.payloads[top_k_indices]
        return top_ids, top_payloads, top_distances

    def __len__(self) -> int:
        return self._size
