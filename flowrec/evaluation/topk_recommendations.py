from __future__ import annotations

import json
import hashlib
import os
import uuid
from pathlib import Path
from typing import Any, Mapping

import torch


def sha256_file(path: str | Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def set_generation_observer(method: Any, observer: Any) -> tuple[Any, Any]:
    """Attach an observer to the SFT generation path and return restoration state."""
    from flowrec.ft_methods.sft.method import SFTMethod

    target = method if isinstance(method, SFTMethod) else getattr(method, "sft_method", None)
    if not isinstance(target, SFTMethod):
        raise TypeError(f"{type(method).__name__} has no SFT generation method")
    previous = target.generation_observer
    target.generation_observer = observer
    return target, previous


def restore_generation_observer(state: tuple[Any, Any] | None) -> None:
    if state is not None:
        target, previous = state
        target.generation_observer = previous


class TopKRecommendationWriter:
    """Stream generated recommendations to a rec-shift-compatible Parquet file.

    Rows are written one evaluation batch at a time.  The requested output and
    its manifest become visible only after :meth:`finalize` succeeds.
    """

    def __init__(
        self,
        *,
        output_path: str | Path,
        dataset: str,
        model_tag: str,
        item_semantic_ids: torch.Tensor,
        item_id_by_semantic_row: torch.Tensor,
        raw_user_id_by_user_id: list[str] | tuple[str, ...] | None = None,
        manifest: Mapping[str, Any] | None = None,
    ) -> None:
        import pyarrow as pa

        output = Path(output_path)
        if output.suffix != ".parquet":
            raise ValueError("recommendations output must have a .parquet suffix")
        catalog = item_semantic_ids.detach().cpu().long()
        row_to_item = item_id_by_semantic_row.detach().cpu().long()
        if catalog.ndim != 2 or catalog.numel() == 0:
            raise ValueError("item_semantic_ids must have shape [num_items, sid_len]")
        if row_to_item.ndim != 1 or row_to_item.numel() != catalog.size(0):
            raise ValueError("item_id_by_semantic_row must match the catalog row count")
        if int(catalog.min()) < 0:
            raise ValueError("catalog semantic IDs must be non-negative")

        self.output_path = output
        self.manifest_path = output.with_suffix(output.suffix + ".manifest.json")
        token = uuid.uuid4().hex
        self._temporary_path = output.parent / f".{output.name}.{token}.tmp"
        self._temporary_manifest_path = output.parent / f".{self.manifest_path.name}.{token}.tmp"
        self.dataset = str(dataset)
        self.model_tag = str(model_tag)
        self._manifest = dict(manifest or {})
        self._catalog = catalog
        self._row_to_item = row_to_item
        self._raw_user_id_by_user_id = (
            None
            if raw_user_id_by_user_id is None
            else tuple(str(value) for value in raw_user_id_by_user_id)
        )
        self._sid_len = int(catalog.size(1))
        self._num_rows = 0
        self._num_users = 0
        self._top_k: int | None = None
        self._writer = None
        self._closed = False

        self._max_token = int(catalog.max())
        self._key_bits = max((self._max_token + 2).bit_length(), 1)
        if self._key_bits * self._sid_len > 62:
            raise ValueError("semantic IDs cannot be packed safely into int64")
        catalog_keys = self._pack(catalog)
        self._sorted_catalog_keys, self._sorted_catalog_rows = torch.sort(catalog_keys)
        if self._sorted_catalog_keys.unique().numel() != catalog.size(0):
            raise ValueError("item catalog contains duplicate semantic IDs")

        self._schema = pa.schema(
            [
                pa.field("dataset", pa.string(), nullable=False),
                pa.field("model_tag", pa.string(), nullable=False),
                pa.field("user_id", pa.string(), nullable=False),
                pa.field("rank", pa.int16(), nullable=False),
                pa.field("item_id", pa.int64(), nullable=False),
                pa.field("semantic_id", pa.list_(pa.int64()), nullable=False),
                pa.field("in_history", pa.bool_(), nullable=False),
            ]
        )

    def _pack(self, token_ids: torch.Tensor) -> torch.Tensor:
        keys = torch.zeros(token_ids.size(0), dtype=torch.int64)
        for depth in range(self._sid_len):
            keys = (keys << self._key_bits) | (token_ids[:, depth].long() + 1)
        return keys

    def _item_ids(self, generated: torch.Tensor) -> torch.Tensor:
        if int(generated.min()) < 0:
            raise ValueError("generated semantic IDs must be non-negative")
        # A token wider than a packed field could alias an earlier SID token.
        if int(generated.max()) > self._max_token:
            raise ValueError("generated semantic ID is not present in the item catalog")
        flat = generated.reshape(-1, self._sid_len)
        keys = self._pack(flat)
        positions = torch.searchsorted(self._sorted_catalog_keys, keys)
        safe_positions = positions.clamp_max(self._sorted_catalog_keys.numel() - 1)
        valid = positions.lt(self._sorted_catalog_keys.numel()) & self._sorted_catalog_keys[
            safe_positions
        ].eq(keys)
        if not bool(valid.all()):
            example = flat[(~valid).nonzero(as_tuple=False)[0, 0]].tolist()
            raise ValueError(f"generated semantic ID {example} is not present in the item catalog")
        catalog_rows = self._sorted_catalog_rows[safe_positions]
        item_ids = self._row_to_item[catalog_rows]
        if bool(item_ids.lt(0).any()):
            raise ValueError("generated catalog row has no mapped item ID")
        return item_ids.reshape(generated.shape[:2])

    def observe(self, batch: Mapping[str, Any], generated_token_ids: torch.Tensor) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        if self._closed:
            raise RuntimeError("recommendation writer is already closed")
        generated = generated_token_ids.detach().cpu().long()
        if generated.ndim == 2:
            generated = generated.unsqueeze(1)
        if generated.ndim != 3 or generated.size(2) != self._sid_len:
            raise ValueError("generated_token_ids must have shape [batch, top_k, sid_len]")

        users = batch.get("raw_user_ids")
        if not isinstance(users, (list, tuple)):
            internal_user_ids = batch.get("user_ids")
            if self._raw_user_id_by_user_id is None or not torch.is_tensor(internal_user_ids):
                raise ValueError(
                    "batch must contain raw_user_ids or mappable tensor user_ids"
                )
            internal_user_ids = internal_user_ids.detach().cpu().long()
            if internal_user_ids.ndim != 1 or internal_user_ids.numel() != generated.size(0):
                raise ValueError("batch user_ids must match the generated batch size")
            if internal_user_ids.numel() and (
                int(internal_user_ids.min()) < 0
                or int(internal_user_ids.max()) >= len(self._raw_user_id_by_user_id)
            ):
                raise ValueError("batch user_id is outside raw_user_id_by_user_id")
            users = [self._raw_user_id_by_user_id[int(user_id)] for user_id in internal_user_ids]
        if len(users) != generated.size(0):
            raise ValueError("batch raw_user_ids must match the generated batch size")
        history = batch.get("history_item_ids")
        history_mask = batch.get("history_mask")
        if not torch.is_tensor(history) or not torch.is_tensor(history_mask):
            raise ValueError("batch must contain tensor history_item_ids and history_mask")
        history = history.detach().cpu().long()
        history_mask = history_mask.detach().cpu().bool()
        if history.shape != history_mask.shape or history.size(0) != generated.size(0):
            raise ValueError("history tensors must match the generated batch size")

        batch_size, top_k, _ = generated.shape
        if self._top_k is None:
            self._top_k = int(top_k)
        elif self._top_k != int(top_k):
            raise ValueError("top_k changed between evaluation batches")

        item_ids = self._item_ids(generated)
        in_history = item_ids.unsqueeze(-1).eq(history.unsqueeze(1))
        in_history &= history_mask.unsqueeze(1)
        in_history = in_history.any(dim=-1)

        user_column = [str(user) for user in users for _ in range(top_k)]
        table = pa.Table.from_arrays(
            [
                pa.array([self.dataset] * (batch_size * top_k), type=pa.string()),
                pa.array([self.model_tag] * (batch_size * top_k), type=pa.string()),
                pa.array(user_column, type=pa.string()),
                pa.array(
                    torch.arange(1, top_k + 1, dtype=torch.int16)
                    .repeat(batch_size)
                    .tolist(),
                    type=pa.int16(),
                ),
                pa.array(item_ids.reshape(-1).tolist(), type=pa.int64()),
                pa.array(generated.reshape(-1, self._sid_len).tolist(), type=pa.list_(pa.int64())),
                pa.array(in_history.reshape(-1).tolist(), type=pa.bool_()),
            ],
            schema=self._schema,
        )
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self._writer is None:
            self._writer = pq.ParquetWriter(
                self._temporary_path,
                self._schema,
                compression="zstd",
                use_dictionary=["dataset", "model_tag", "user_id"],
            )
        self._writer.write_table(table)
        self._num_rows += int(table.num_rows)
        self._num_users += int(batch_size)

    def finalize(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("recommendation writer is already closed")
        if self._writer is None:
            raise RuntimeError("no recommendation batches were observed")
        self._writer.close()
        self._writer = None
        payload = {
            **self._manifest,
            "dataset": self.dataset,
            "model_tag": self.model_tag,
            "output_path": str(self.output_path),
            "num_users": self._num_users,
            "num_rows": self._num_rows,
            "top_k": self._top_k,
            "schema_version": "flowrec_topk_recommendations_v1",
            "rec_sha256": sha256_file(self._temporary_path),
        }
        self._temporary_manifest_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.replace(self._temporary_path, self.output_path)
        os.replace(self._temporary_manifest_path, self.manifest_path)
        self._closed = True
        return payload

    def abort(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        self._temporary_path.unlink(missing_ok=True)
        self._temporary_manifest_path.unlink(missing_ok=True)
        self._closed = True
