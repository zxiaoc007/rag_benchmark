from typing import Any
from typing import Generic
from typing import TypeVar
from typing import cast
from typing import overload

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
from .utils import pre_allocate_and_append


class FAISSNumpyVectorDBClient(
    BaseVectorDBClient[IdType, PayloadType],
    Generic[IdType, PayloadType],
):
    def __init__(
        self,
        vec_dim: int | None = None,
        index_type: str = "Flat",
        index_metric: Any = faiss.METRIC_INNER_PRODUCT,
        use_custom_ids: bool | None = None,
        use_payloads: bool | None = None,
        validate_ids: bool = False,
        pre_alloc_memory: bool = True,
    ):
        """
        In-memory VectorDB with FAISS index and "database" represented by in-memory numpy array.

        You can use custom IDs (that will slow down updates, deletes and search), or use positional indices
        based on insertion order. Note that positional indices of records change after deletes and updates.

        This client requires you to preprocess your data into a numpy array beforehand.
        If your data contains fields with different data types, use numpy structured arrays
        https://numpy.org/doc/stable/user/basics.rec.html.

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

            use_custom_ids: a ``True/False`` flag indicating whether custom IDs should be used in the database
                instead of simple positional indices.

                If ``True``, database will reference records using custom provided IDs.

                If ``False``, database will reference records using their positional index.
                Note that positional index of records will change when :py:obj:`update()` or :py:obj:`delete()`
                operations are performed.

                If not specified, will be inferred from data upon first :py:obj:`add()` call.

            use_payloads: a ``True/False`` flag indicating whether database will include payloads (some data).

                If ``True``, database will contain some data payloads associated with vectors,
                and :py:obj:`add()` operations will require ``payloads`` argument.

                If ``False``, database will only contain vector index with no data payloads.

                If not specified, will be inferred from data upon first :py:obj:`add()` call.

            validate_ids: a ``True/False`` flag indicating whether IDs must be checked during add/update/delete
                operations. This will preserve integrity of the database, but will result in slower performance.

                The checks will include the following:

                #. Unique IDs provided to :py:obj:`add()` and :py:obj:`update()` operations.
                #. IDs don't contain ``Inf`` and ``NaN`` values
                #. IDs provided to :py:obj:`add()` operation don't already exist in the database.

            pre_alloc_memory: pre-allocate memory on inserts.

                If ``True``, ``add()`` operations will double allocated memory until it can fit the desired data.
                This leads to more memory allocated than is required to hold the data (up to 2x),
                but provides significant speedups for repeated ``add()`` operations.

                If ``False``, every ``add()`` operation will re-allocate memory to exactly fit the desired data,
                and copy original data into new memory along with added records.
                This leads to a significant overhead when ``add()`` is performed. E.g. even adding just 1 record
                to a database with 1M records will lead to (1M + 1) records being copied.
        """
        self.index: faiss.Index | None = None
        self._payloads: NDArray[PayloadType] | None = None
        self._ids: NDArray[IdType] | None = None
        self.index_type = index_type
        self.index_metric = index_metric
        self.vec_dim: int | None = vec_dim
        self.use_custom_ids: bool | None = use_custom_ids
        self.use_payloads: bool | None = use_payloads
        self.validate_ids: bool = validate_ids
        self.pre_alloc_memory: bool = pre_alloc_memory
        self._size: int = 0  # data size

    @property
    def _raw_index(self) -> faiss.Index | None:
        """
        Return raw flat index without IDMap that operates on positional indices of elements.
        """
        if self.index is None:
            return None
        elif self.use_custom_ids:
            # cast is for typechecker, it doesn't do anything at runtime
            return cast(faiss.IndexIDMap, self.index).index
        else:
            return self.index

    @property
    def vectors(self) -> NDArray[np.float16]:
        if self.index is None:
            raise ValueError("Database has not been initialized")
        return self._raw_index.reconstruct_n(0, len(self))  # type: ignore[call-arg]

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

    def _infer_vec_dim(self, vectors: NDArray[Any]) -> int:
        """
        Infer vector dimension from specified array.

        If a 2D array, second dimension is used.
        If a 1D array, its length is used.
        If it's not a 2D or 1D array, an error will be raised.

        Args:
            vectors: a 1D or 2D array of vectors.

        Returns:
            inferred vector dimension.

        Raises:
            ValueError: if array is not 1D or 2D
        """
        if vectors.ndim == 1:
            return vectors.size
        elif vectors.ndim == 2:
            return vectors.shape[1]
        else:
            raise ValueError("Expecting a 1D or 2D array")

    def _init_index(self, vec_dim: int):
        self.vec_dim = vec_dim
        # `cast()` is for type checking only, it doesn't do anything at runtime
        sub_index: faiss.Index = cast(faiss.Index, faiss.index_factory(vec_dim, self.index_type, self.index_metric))
        if self.use_custom_ids is None:
            raise ValueError("Unable to initialize index without 'use_custom_id' specified.")
        elif self.use_custom_ids:
            self.index = faiss.IndexIDMap(sub_index)
        else:
            self.index = sub_index

    def _check_ids_and_payloads_requirements(
        self,
        ids: NDArray[IdType] | None,
        payloads: NDArray[PayloadType] | None,
    ):
        """
        Check that ``ids`` and ``payloads`` are aligned with requirements for ``use_custom_ids`` and ``use_payloads``.

        If ``use_custom_ids`` or ``use_payloads`` have not been specified, they are initialized based on input data.

        Args:
            ids: an array of ids (or ``None``) provided by user
            payloads: an array of payloads (or ``None``) provided by user

        Raises:
            ValueError: if ``ids`` or ``payloads`` argument is not aligned with ``use_custom_ids`` and ``use_payloads``.
        """
        # if use_custom_ids and use_payloads were unset, set them based on provided data (on first add)
        if self.use_custom_ids is None:
            self.use_custom_ids = ids is not None
        if self.use_payloads is None:
            self.use_payloads = payloads is not None

        # now check that provided arguments make sense based on `use_custom_ids` and `use_payloads`
        # ids
        if not self.use_custom_ids and ids is not None:
            raise ValueError("Database was initialized without IDs, so IDs are not supported")
        if self.use_custom_ids and ids is None:
            raise ValueError("Database was initialized with IDs, so IDs are required")
        # payloads/data
        if not self.use_payloads and payloads is not None:
            raise ValueError("Database was initialized without payloads, so payloads are not supported")
        if self.use_payloads and payloads is None:
            raise ValueError("Database was initialized with payloads, so payloads are required")

    def _infer_and_init_index(self, vectors: NDArray[Any]):
        """
        Infer vector dimension from ``vectors`` and initialize index according to it.

        Args:
            vectors: a 2D array of vectors or 1D array with one vector
        """
        # infer vector dimension is not specified in constructor
        vec_dim = self.vec_dim or self._infer_vec_dim(vectors)
        self._init_index(vec_dim=vec_dim)

    def _infer_and_init_ids_and_payloads(self, ids: NDArray[IdType] | None, payloads: NDArray[PayloadType] | None):
        """
        Initialize ``self.ids`` and ``self.payloads`` based on provided ``ids`` and ``payloads``,
        and requirements for ``use_custom_ids`` and ``use_payloads``.
        """
        # first check that we were not provided IDs and payloads when we are not supposed to use them
        self._check_ids_and_payloads_requirements(ids, payloads)

        if payloads is None:
            # if payloads are not provided, then database doesn't use payloads (it simply uses vector index)
            # that means that we don't need to keep track of ids either,
            # because our vector index handles them on its own
            self._payloads = None
            self._ids = None
        else:
            # payloads dimensions
            if payloads.ndim == 0:
                if payloads.size == 1:
                    # scalar, so we can use dimension as 1
                    payload_dim = (0,)
                else:
                    raise ValueError("Cannot infer dimensions of payloads from empty dimensionless array")
            elif payloads.ndim == 1:
                payload_dim = (0,)
            else:
                # >1 dimensions
                payload_dim = (0, *payloads.shape[1:])
            # initialize empty array for payloads
            self._payloads = np.array([], dtype=payloads.dtype).reshape(payload_dim)
            # now figure out whether we also need ids
            if self.use_custom_ids:
                # this assertion is only a fallback, and a hint for type checker,
                # since we already ruled out this situation above in "_check_ids_and_payloads_requirements";
                assert ids is not None
                self._ids = np.array([], dtype=ids.dtype)
            else:
                # we don't use id_map
                self._ids = None

    @property
    def is_initialized(self) -> bool:
        """
        A boolean ``True/False`` indicating whether index and payloads has been initialized.
        """
        return (
            # database requirements must be set
            # (they are either provided through constructor or inferred on the first "add()")
            self.vec_dim is not None
            and self.use_custom_ids is not None
            and self.use_payloads is not None
            # index must be initialized
            and self.index is not None
            # payloads must be initialized if payloads are used
            and (self.payloads is not None or not self.use_payloads)
            # ids must be initialized if payloads are used and custom ids are used
            and (self.ids is not None or not self.use_custom_ids or not self.use_payloads)
        )

    def _add_vectors(self, vectors: NDArray[np.number[Any]], ids: NDArray[IdType] | None = None):
        """
        Add vectors to the index.

        This function expects ``vectors`` and ``ids`` to have already been converted to the right shapes,
        and to have the same number of records each.
        """
        if self.use_custom_ids:
            self.index.add_with_ids(vectors, ids)  # type: ignore[call-arg]
        else:
            self.index.add(vectors)  # type: ignore[call-arg]

    _T = TypeVar("_T", bound=Any)

    @overload
    def _append_to_array_handling_none(
        self,
        base: NDArray[_T],
        append: NDArray[_T] | None,
        orig_size: int,
        arr_name: str,
    ) -> tuple[int, NDArray[_T]]:
        ...

    @overload
    def _append_to_array_handling_none(
        self,
        base: None,
        append: NDArray[_T] | None,
        orig_size: int,
        arr_name: str,
    ) -> tuple[int, None]:
        ...

    # general version so typecheckers don't complain (technically, previous ones are covering all practical situations)
    @overload
    def _append_to_array_handling_none(
        self,
        base: NDArray[_T] | None,
        append: NDArray[_T] | None,
        orig_size: int,
        arr_name: str,
    ) -> tuple[int, NDArray[_T] | None]:
        ...

    def _append_to_array_handling_none(
        self,
        base: NDArray[_T] | None,
        append: NDArray[_T] | None,
        orig_size: int,
        arr_name: str,
    ) -> tuple[int, NDArray[_T] | None]:
        """
        Append elements from ``append`` to the ``base`` array.

        If both of them are ``None``, nothing happens.

        If only one of them is ``None``, raise an error.

        Args:
            base: array to append to
            append: array with new records that will be appended to ``base``
            arr_name: name of array to use in raised errors

        Raises:
            ValueError: if one of the arrays is ``None`` and another one isn't
        """
        if base is None and append is None:
            # nothing to do
            return 0, None
        elif base is not None and append is not None:
            # both are numpy arrays, append
            return pre_allocate_and_append(
                base, append, orig_size=orig_size, pre_allocate_2x=self.pre_alloc_memory, always_copy=True
            )
        elif base is None and append is not None:
            raise ValueError(f"Cannot add {arr_name} to a database that was initialized without {arr_name}")
        else:  # base is not None and append is None
            raise ValueError(f"Cannot add data without {arr_name} to a database that was initialized with {arr_name}")

    def _id_to_idx_set(self, ids: NDArray[IdType]) -> NDArray[np.int_]:
        """
        Get positional indices of specified ``ids``, and return indices of all found elements as a set
        (in arbitrary order).

        The output will be in random order and (potentially) without repeated elements.
        It will also exclude any ids that don't exist in the database.

        Args:
            ids: an array of arbitrary dimensions representing ids to find.
                Any ids that don't exist in the database will be skipped without errors.

        Returns:
            a 1D array with positional indices corresponding to elements from ``ids``.
        """
        if self.ids is not None:
            # we need to find positional indices in `self.ids`
            # TODO: THIS IS INEFFICIENT - NEED SOME KIND OF HASH MAP
            idx = np.where(np.isin(self.ids, ids))[0]  # "0" here is the axis
            return idx
        else:
            # we don't use IDs, so we interpret input as positional indices,
            # and we simply return it after filtering out invalid entries

            # if not a 1D array, convert it to 1D
            if ids.ndim != 1:
                ids = ids.ravel()
            # filter out invalid entries
            return ids[(ids >= 0) & (ids < len(self))]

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
        if self.ids is not None:
            # TODO: THIS IS INEFFICIENT - NEED SOME KIND OF HASH MAP
            sorter = np.argsort(self.ids)
            return sorter[np.searchsorted(self.ids, ids, sorter=sorter)]
        else:
            return ids

    @staticmethod
    def _check_ids_unique(ids: NDArray[IdType]):
        unique_ids = np.unique(ids)
        if len(unique_ids) != len(ids):
            raise ValueError("Provided IDs are not unique")

    def _check_ids_exist(self, ids: NDArray[IdType]):
        if self.ids is not None:
            # check IDs against existing custom IDs
            if not np.isin(ids, self.ids, assume_unique=False).all():
                raise KeyError("Some of the provided IDs do not exist")
        else:
            # we don't use custom IDs, need to check that all elements are between 0 and n_items - 1
            if ((ids < 0) | (ids > len(self))).any():
                raise KeyError(
                    "Some of the provided IDs are invalid. Expecting values between 0 and (total # elements - 1)."
                )

    def _check_ids_do_not_exist(self, ids: NDArray[IdType], assume_unique: bool):
        if self.ids is None:
            raise ValueError("Database does not use custom IDs")
        else:
            if np.isin(ids, self.ids, assume_unique=assume_unique).any():
                raise ValueError("Some of the provided IDs already exist in the database")

    # ids and payloads
    @overload
    def _reshape_vectors_and_payloads(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType],
        payloads: ScalarOrArray[PayloadType],
    ) -> tuple[NDArray[np.number[Any]], NDArray[IdType], NDArray[PayloadType]]:  # vectors, ids, payloads
        ...

    # payloads only
    @overload
    def _reshape_vectors_and_payloads(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: None,
        payloads: ScalarOrArray[PayloadType],
    ) -> tuple[NDArray[np.number[Any]], None, NDArray[PayloadType]]:  # vectors, ids, payloads
        ...

    # ids only
    @overload
    def _reshape_vectors_and_payloads(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType],
        payloads: None,
    ) -> tuple[NDArray[np.number[Any]], NDArray[IdType], None]:  # vectors, ids, payloads
        ...

    # niether ids, nor payloads
    @overload
    def _reshape_vectors_and_payloads(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: None,
        payloads: None,
    ) -> tuple[NDArray[np.number[Any]], None, None]:  # vectors, ids, payloads
        ...

    # ids and payloads or no payloads
    # (this is just for generality since typecheckers can't figure it out from previous ones)
    @overload
    def _reshape_vectors_and_payloads(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType],
        payloads: ScalarOrArray[PayloadType] | None,
    ) -> tuple[NDArray[np.number[Any]], NDArray[IdType], NDArray[PayloadType] | None]:  # vectors, ids, payloads
        ...

    # general version so typecheckers don't complain (technically, previous ones are covering all practical situations)
    @overload
    def _reshape_vectors_and_payloads(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType] | None = None,
        payloads: ScalarOrArray[PayloadType] | None = None,
    ) -> tuple[NDArray[np.number[Any]], NDArray[IdType] | None, NDArray[PayloadType] | None]:  # vectors, ids, payloads
        ...

    def _reshape_vectors_and_payloads(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType] | None = None,
        payloads: ScalarOrArray[PayloadType] | None = None,
    ) -> tuple[NDArray[np.number[Any]], NDArray[IdType] | None, NDArray[PayloadType] | None]:  # vectors, ids, payloads
        # convert `vectors`` to numpy array, if they are not already a numpy array
        if not isinstance(vectors, np.ndarray):
            vectors = np.array(vectors)

        # handle empty array
        if vectors.size == 0:
            # we will interpret 1D empty array as an array of (0 x vec_dim), if it's set
            if self.vec_dim is not None and vectors.ndim == 1:
                # we know the dimensions, so convert it
                vectors = vectors.reshape(0, self.vec_dim)
            elif vectors.ndim == 1:
                # it's an empty vector; we consider it as 0x1 array,
                # meaning that we treat it as 0 vectors of size 1 each
                vectors = vectors.reshape(0, 1)
            else:
                # 2D or higher - leave as is for now;
                # we do some checks on dimensions later
                pass

        # now convert `vectors` to correct shape
        if vectors.ndim == 0:
            # scalar
            # we interpret it as a single vector of size 1 and convert it to 1x1 2D array
            vectors = vectors.reshape(1, 1)
        elif vectors.ndim == 1:
            # 1D vector
            # if we know dimension, and it's 1, then convert it to 2D array with one column
            if self.vec_dim is not None and self.vec_dim == 1:
                vectors = vectors.reshape(-1, 1)
            else:
                # otherwise we treat it as a single vector which we convert to a 2D array with one row
                vectors = vectors.reshape(1, -1)
        elif vectors.ndim == 2:
            # all good, nothing to do, it's already a 2D array
            pass
        else:
            raise ValueError(f"'vectors' must be a 1D or 2D array, got a {vectors.ndim}D array")

        # check that vectors have correct dimensions
        if self.vec_dim is not None and vectors.shape[1] != self.vec_dim:
            raise ValueError(f"Unexpected vector dimensions. Expecting {self.vec_dim}, got {vectors.shape[1]}")

        n_vectors = vectors.shape[0]

        # check IDs
        if ids is not None:
            # convert `ids` to a numpy array if it's not already a numpy array
            if not isinstance(ids, np.ndarray):
                ids = np.array(ids)

            # check that n_ids == n_vectors
            if ids.size != n_vectors:
                raise ValueError(f"Number of provided IDs {ids.size} does not match number of vectors {n_vectors}")

            # now convert `ids` to correct shape
            if ids.size == 0:
                # empty array, treat it as 0-size 1D vector
                ids = ids.reshape(0)
            elif ids.ndim == 0:
                # scalar, treat it as a vector of size 1
                ids = ids.reshape(1)
            elif ids.ndim == 1:
                # nothing to do - it's 1D already
                pass
            else:
                # >1 dimensions - error
                raise ValueError(f"Invalid shape of IDs array {ids.shape} - must be a scalar or 1D array")

        # check payloads
        if payloads is not None:
            # get required dimensions for payloads, if already set
            if self.payloads is not None:
                payload_dim = self.payloads.shape[1:]
            else:
                payload_dim = None

            # convert `payloads` to a numpy array if it's not already a numpy array
            if not isinstance(payloads, np.ndarray):
                payloads = np.array(payloads)

            # now, convert ``payloads`` to correct shape
            if payloads.size == 0:
                # empty array;
                # if dimensions specified, keep them
                if payloads.ndim > 1:
                    # keeping payloads as is
                    pass
                # ndim is 1 (1D array);
                # if we know expected dimensions, we will convert to them, if not, we treat it as a 1D array
                elif payload_dim is None:
                    # we don't know expected shape - consider it an empty 1D array
                    pass
                else:
                    # reshape payloads to (0 x expected shape)
                    payloads = payloads.reshape(0, *payload_dim)
            elif payloads.ndim == 0:
                # scalar, convert it to 1D (we will check if it fits existing payload shape later)
                payloads = payloads.reshape(1)
            else:
                # 1D or higher - this is what we want, keeping it as is
                pass

            # check that n_payloads == n_vectors
            if payloads.shape[0] != n_vectors:
                raise ValueError(
                    f"Number of data payloads {payloads.shape[0]} does not match number of vectors {n_vectors}"
                )
            # check that dimensions of payloads == dimensions of existing self.payloads
            if payload_dim is not None and payloads.shape[1:] != payload_dim:
                raise ValueError(
                    f"Provided data payload dimensions ({' x '.join([str(d) for d in payloads.shape])})"
                    f" do not match expected ({' x '.join(['N'] + [str(d) for d in payload_dim])})"
                )

        return vectors, ids, payloads

    def add(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType] | None = None,
        payloads: ScalarOrArray[PayloadType] | None = None,
    ):
        """
        Add specified ``vectors`` to the database, optionally with custom ``ids`` and ``payloads`` payloads.

        Args:
            vectors: a 1D vector or 2D array of vectors.
                If not a ``numpy`` array, will be converted to a ``numpy`` array.
            ids: an optional scalar id or a 1D array of ids corresponding to vectors.
                If not a ``numpy`` array, will be converted to a ``numpy`` array.
            payloads: an optional array of data payloads associated with vectors.
                If not a ``numpy`` array, will be converted to a ``numpy`` array.
        """
        vectors, ids, payloads = self._reshape_vectors_and_payloads(vectors, ids, payloads)
        # init database, if it hasn't been initialized
        if not self.is_initialized:
            self._infer_and_init_ids_and_payloads(ids, payloads)
            self._infer_and_init_index(vectors)

        # now validate IDs if requested (this is computationally intensive)
        if self.validate_ids and self.ids is not None and ids is not None:
            # check that IDs don't contain NaN and infinite values
            if not np.isfinite(ids).all():
                raise ValueError("IDs cannot be 'Inf' or 'NaN'")
            # check that IDs are unique
            self._check_ids_unique(ids)
            # check that none of the IDs exist
            self._check_ids_do_not_exist(ids, assume_unique=True)

        # add payloads
        self._add_vectors(vectors, ids)
        orig_size = self._size
        self._size, self._payloads = self._append_to_array_handling_none(
            self._payloads, payloads, orig_size=orig_size, arr_name="payloads"
        )
        # we only need to keep track of indices if we use payloads at all,
        # otherwise vector index handles ids on its own
        if self.payloads is not None:
            _, self._ids = self._append_to_array_handling_none(self._ids, ids, orig_size=orig_size, arr_name="IDs")

    def _get(self, ids: NDArray[IdType], check_ids_exist: bool) -> NDArray[PayloadType]:
        if self.payloads is None:
            raise ValueError("Get is not supported for database without payloads")
        if check_ids_exist:
            self._check_ids_exist(ids)
        return self.payloads[self._id_to_idx(ids)]

    def get(self, ids: ScalarOrArray[IdType]) -> NDArray[PayloadType]:
        """
        Get data (payloads) corresponding to specified ``ids``.

        If payloads are not used (i.e. database is used as vector index only), an error will be raised.

        Args:
            ids: scalar id or an array of arbitrary shape with IDs for which payloads need to be retrieved.
                Repeated IDs are allowed and will result in repeated output payloads in the same positions.

        Returns:
            an array of the same shape as the input with data payloads corresponding to requested ``ids``.
        """
        if not isinstance(ids, np.ndarray):
            ids = np.array(ids)
        return self._get(ids, check_ids_exist=True)

    def delete(self, ids: ScalarOrArraySet[IdType]):
        """
        Delete records with requested ``ids``.

        Duplicates are allowed, and any non-existent IDs will be ignored.

        Args:
            ids: an array of IDs to delete records for.
        """
        if ids is None:
            raise ValueError("IDs required for delete()")
        ids = ensure_1d(ids)
        # if array is empty, simply exit
        if ids.size == 0:
            return

        if self._ids is not None or self._payloads is not None:
            orig_size = self._size
            # need to find positional indices to delete data from our arrays
            # NOTE: FUNCTION _id_to_idx IS INEFFICIENT AND WILL SLOW DOWN THE DELETE
            idx = self._id_to_idx_set(ids)
            # if indices are empty (after excluding nonexistent), simply exit
            if idx.size == 0:
                return
            new_size = 0
            if self._payloads is not None:
                # this will copy data
                new_payloads = np.delete(self._payloads[:orig_size], idx, axis=0)
                new_size = len(new_payloads)
                if self.pre_alloc_memory:
                    self._payloads[:new_size] = new_payloads
                else:
                    self._payloads = new_payloads
            if self._ids is not None:
                # this will copy data
                new_ids = np.delete(self._ids[:orig_size], idx, axis=0)
                new_size = len(new_ids)
                if self.pre_alloc_memory:
                    self._ids[:new_size] = new_ids
                else:
                    self._ids = new_ids
            # reset size
            self._size = new_size
        # delete vectors from FAISS index
        # Note: faiss uses actual ids
        self.index.remove_ids(ids)  # type:ignore[call-arg]

    def update(
        self,
        vectors: ScalarOrArray[Numeric],
        ids: ScalarOrArray[IdType],
        payloads: ScalarOrArray[PayloadType] | None = None,
        add_nonexistent: bool = False,
    ):
        """
        Update vectors and payloads of the specified ``ids``.

        Args:
            vectors: a 1D vector or 2D array of vectors.
                If not a ``numpy`` array, will be converted to a ``numpy`` array.
            ids: a scalar id or a 1D array of ids corresponding to vectors.
                If not a ``numpy`` array, will be converted to a ``numpy`` array.
            payloads: an optional array of data payloads associated with vectors.
                If not a ``numpy`` array, will be converted to a ``numpy`` array.
            add_nonexistent: a ``True//False`` flag specifying whether records corresponding to ``ids`` that are
                not currently in the database should be created.

                If ``True``, then if ``ids`` contain some "new" records (i.e. those IDs do not exist in
                the database yet), those records will be added to the database.

                If ``False``, then ``ids`` must only contain IDs that exist in the database,
                otherwise an error will be raised
        """
        # convert inputs to proper numpy arrays
        vectors, ids, payloads = self._reshape_vectors_and_payloads(vectors, ids, payloads)

        # make sure IDs are provided
        if ids is None:
            raise ValueError("IDs required for update()")

        # check uniqueness of IDs
        if self.validate_ids:
            self._check_ids_unique(ids)

        # raise an error if `add_nonexistent == True` and we have non-existent IDs
        if not add_nonexistent:
            if self.ids is None and self.use_custom_ids:
                # TODO: can't check for existence of IDs directly through FAISS (if we don't keep track of IDs)
                # skipping the check for now
                pass
            else:
                self._check_ids_exist(ids)

        # delete whatever we can find
        self.delete(ids)

        # if database uses ids then we pass them to `add()`,
        # otherwise those are just positional indices required for deletion
        if self.use_custom_ids:
            ids_to_add = ids
        else:
            ids_to_add = None

        # add all records to the database;
        # NOTE: positional indices will change
        self.add(vectors, ids_to_add, payloads)

    def search(
        self, query_vectors: ScalarOrArray[Numeric], top_k: int
    ) -> tuple[NDArray[IdType], NDArray[PayloadType] | None, NDArray[np.float16]]:  # ids, payloads, distances
        """
        Search index and database for ``top_k`` nearest neighbours of each query vector.
        Neighbours are sorted from closest to farthest.

        .. note::

            If ``top_k`` is greater than total number of documents in the database,
            all documents are returned in order of closest to farthest,
            and search result for each query will contain less than ``top_k`` documents.

        Args:
            query_vectors: a 1D query vector or 2D array of query vectors
            top_k: number of nearest neighbours to return for each query vector

        Returns:
            3 values

            * a 2D array (n_query_vectors x top_k) of ids of found nearest vectors
            * a 2D array (n_query_vectors x top_k) of their payloads.
              If database doesn't have payloads (it simply stores vector index), this value will be ``None``
            * a 2D list/array (n_query_vectors x top_k) of similarity scores or distances
              from the requested query vectors.
              Usage of distances vs similarity scores depends on the database/index settings.

            .. note::

                If ``top_k`` is greater than total number of documents in the database,
                the ``top_k`` in the array sizes above should be replaced by total number of documents,
                so more accurate array sizes are (``n_query_vectors x min(top_k, total_n_documents)``).
        """
        if self.index is None or not self.is_initialized:
            raise ValueError("Unable to perform search when index has not been initialized yet")

        if top_k < 0:
            raise ValueError(f"Invalid value for 'top_k': {top_k}. Expecting a non-negative integer")

        query_vectors, _, _ = self._reshape_vectors_and_payloads(query_vectors, None, None)
        n_queries = query_vectors.shape[0]
        # cut off all unnecessary "-1" padding when top_k is greater than total number of vectors
        top_k = min(top_k, len(self))
        # determine which FAISS index to use (so we either get IDs or positional indices)
        if self.payloads is None:
            # we don't return payloads, so we can rely on FAISS IDMap to produce actual IDs
            # (whether they are used or not)
            index_to_use = self.index
        else:
            # we use payloads, so it's cheaper for us to get positional indices
            # and then find IDs ourselves
            index_to_use = self._raw_index
        # assertion for typechecker and as a fallback;
        # if logic is correct, this should never happen when index is not None,
        # and we were supposed to check for this above
        assert index_to_use is not None

        if top_k == 0:
            # edge case - don't hit FAISS index in this case and just return empty arrays
            distances = np.array([], dtype=np.float16).reshape(n_queries, 0)
            ids_or_idx = np.array([], dtype=np.int_).reshape(n_queries, 0)
        else:
            # search index
            distances, ids_or_idx = cast(
                # 'cast' is simply for a type checker since FAISS doesn't provide typehints;
                # it doesn't do anything at runtime
                tuple[NDArray[np.float16], NDArray[np.int_]],
                index_to_use.search(query_vectors, top_k),  # type: ignore[call-arg]
            )
        if self.payloads is not None:
            # we were supposed to get positional indices - use them to get payloads
            payloads = self.payloads[ids_or_idx]
            # if we use custom ids, we need to get them manually
            if self.ids is not None:
                ids = self.ids[ids_or_idx]
            else:
                # we are using positional indices only, simply pass them through
                ids = cast(NDArray[IdType], ids_or_idx)
            # resize payloads in place (without copy)
            payloads.resize(n_queries, top_k)
        else:
            # we don't use payloads, so no special treatment is needed, we rely on FAISS output
            payloads = None
            ids = cast(NDArray[IdType], ids_or_idx)

        # resize ids and distances in place (without copy)
        ids.resize(n_queries, top_k)
        distances.resize(n_queries, top_k)

        return ids, payloads, distances

    def __len__(self) -> int:
        if self.index is None:
            return 0
        else:
            return self.index.ntotal
