from collections import OrderedDict
from typing import Any
from typing import Generic
from typing import cast

import faiss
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


class FAISSDictVectorDBClient(BaseVectorDBClient[IdType, PayloadType], Generic[IdType, PayloadType]):
    def __init__(
        self,
        vec_dim: int,
        index_type: str = "Flat",
        index_metric: Any = faiss.METRIC_INNER_PRODUCT,
    ):

        """
        In-memory VectorDB with FAISS index and "database" represented by in-memory python dictionary.

        Args:
            vec_dim: vector dimensions (# elements per vector).
                If not specified, it will be inferred from data upon first :py:obj:`add()` call.

            index_type: a string representing index type as specified in ``faiss.index_factory()``.

                .. note::

                    * index must support flat ``add()`` operation (NOT ``add_with_ids()``)
                    * if you are planning to use :py:obj:`vectors` property, it must also support ``reconstruct_n()``
                      operation

            index_metric: faiss vector similarity metric - an object of the form ``faiss.METRIC_XX``,
                e.g. ``faiss.METRIC_L1`` or ``faiss.METRIC_L2`` or ``faiss.METRIC_INNER_PRODUCT``, etc.
        """
        self.vec_dim = vec_dim
        self.index_type = index_type
        self.index_metric = index_metric
        # `cast()` is for type checking only, it doesn't do anything at runtime
        self.index = cast(faiss.Index, faiss.index_factory(vec_dim, self.index_type, self.index_metric))

        self.payloads = OrderedDict[IdType, PayloadType]()  # Dictionary to store metadata

    def get(self, ids: ScalarOrArray[IdType]) -> list[PayloadType]:
        if ids is None:
            raise ValueError("IDs are required")
        ids = ensure_1d(ids)
        return [self.payloads[id] for id in ids]

    @staticmethod
    def _reshape_inputs(
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType],
        payloads: ScalarOrArray[PayloadType],
    ) -> tuple[NDArray[np.number[Any]], NDArray[IdType], NDArray[PayloadType]]:  # vectors, ids, payloads
        if ids is None:
            raise ValueError("IDs are required")
        if payloads is None:
            raise ValueError("Data payloads are required")

        vectors = ensure_2d(vectors)
        ids = ensure_1d(ids)
        payloads = ensure_1d(payloads, allow_higher_dim=True)

        # check that payloads, ids and vectors all have the same length
        if len(ids) != len(vectors):
            raise ValueError(
                f"Number of provided IDs {len(ids)} does not match number of provided vectors {len(vectors)}"
            )
        if len(payloads) != len(vectors):
            raise ValueError(
                f"Number of provided payloads {len(payloads)}"
                f" does not match number of provided vectors {len(vectors)}"
            )

        return vectors, ids, payloads

    def add(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType] | None = None,
        payloads: ScalarOrArray[PayloadType] | None = None,
    ):
        vectors, ids, payloads = self._reshape_inputs(vectors, ids, payloads)
        for id, payld in zip(ids, payloads):
            if id in self.payloads:
                raise KeyError(f"ID {id} already exists")
            self.payloads[id] = payld
        # add vectors in batch
        self.index.add(vectors)  # type: ignore[call-arg]

    def update(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType],
        payloads: ScalarOrArray[PayloadType] | None = None,
        add_nonexistent: bool = False,
    ):
        vectors, ids, payloads = self._reshape_inputs(vectors, ids, payloads)

        existing_ids = list(set(ids) & set(self.payloads.keys()))
        # error out if we have non-existent records and `add_nonexistent` is False
        if not add_nonexistent and len(existing_ids) != len(ids):
            raise ValueError(
                "Some of the specified records do not exist."
                " Set 'add_nonexistent=True' if you want to ignore this error."
            )
        # For updating vectors in FAISS, need to remove and re-add;
        # and we will need to remove and re-add data to self.payloads as well to keep order of data aligned
        self.delete(existing_ids)
        # now add all data
        self.add(vectors, ids, payloads)

    def delete(self, ids: ScalarOrArraySet[IdType]):
        if ids is None:
            raise ValueError("IDs are required")
        ids = ensure_1d(ids)
        # find positional indices
        id_to_idx = {id: i for i, id in enumerate(self.payloads.keys())}

        idx_to_remove: list[int] = []
        for id in ids:
            if id in self.payloads:
                del self.payloads[id]
                idx_to_remove.append(id_to_idx[id])
        # remove vectors from index in batch
        self.index.remove_ids(np.array(idx_to_remove))

    def search(
        self,
        query_vectors: ScalarOrArray[Numeric],
        top_k: int,
    ) -> tuple[list[list[IdType]], list[list[PayloadType]], list[list[float]]]:  # ids, payloads, distances
        # see docstring in the base class

        if top_k < 0:
            raise ValueError(f"Invalid value for 'top_k': {top_k}. Expecting a non-negative integer")

        # convert to numpy array and check that it's a 2D array
        query_vectors = ensure_2d(query_vectors)

        n_queries = query_vectors.shape[0]

        # cut off all unnecessary "-1" padding when top_k is greater than total number of vectors
        top_k = min(top_k, len(self))

        if top_k == 0:
            # edge case - don't hit FAISS index in this case and just return empty arrays
            distances = np.array([], dtype=np.float16).reshape(n_queries, 0)
            indices = np.array([], dtype=np.int_).reshape(n_queries, 0)
        else:
            # search using FAISS
            distances, indices = cast(
                # 'cast' is simply for a type checker since FAISS doesn't provide typehints;
                # it doesn't do anything at runtime
                tuple[NDArray[np.float16], NDArray[np.int_]],
                self.index.search(query_vectors, top_k),  # type: ignore[call-arg]
            )
        # distances can be converted to list
        dst_2d_list: list[list[float]] = distances.reshape(n_queries, top_k).tolist()
        # resize array in place
        idx_2d_list: list[list[int]] = indices.reshape(n_queries, top_k).tolist()
        # get ids for found records based on their indices
        idx_to_id: list[IdType] = list(self.payloads.keys())
        ids_2d_list = [[idx_to_id[i] for i in qry_top_k_indices] for qry_top_k_indices in idx_2d_list]
        pld_2d_list = [[self.payloads[id] for id in qry_top_k_ids] for qry_top_k_ids in ids_2d_list]
        # construct 2D list of tuples with the resutls
        return ids_2d_list, pld_2d_list, dst_2d_list

    def __len__(self) -> int:
        return len(self.payloads)
