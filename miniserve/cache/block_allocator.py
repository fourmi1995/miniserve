"""KV cache 的块分配器（Phase 2）。

设计要点：
- 空闲块用 `deque` 管，`allocate` / `free` 都是 O(1)；
- **按需分配**：一条 sequence 只有当前块写满时才申请新块，而不是启动时按
  `max_model_len` 预占整段 —— 这是分页相对「连续预分配」省显存的根源；
- 不做引用计数（prefix cache / beam 共享块是 Phase 5 的可选项），
  但块表是可映射的，加 refcount 时不用改数据结构。
"""

from __future__ import annotations

from collections import deque
from typing import Iterable, Iterator, List


def blocks_for(num_tokens: int, block_size: int) -> int:
    """容纳 num_tokens 个 token 需要多少块（至少 1 块对应 0 token 时返回 0）。"""
    if num_tokens <= 0:
        return 0
    return (num_tokens + block_size - 1) // block_size


class BlockAllocator:
    """全局空闲块池。所有 sequence 共用同一个 pool。"""

    def __init__(self, num_blocks: int, block_size: int):
        if num_blocks <= 0:
            raise ValueError(f"num_blocks 必须 > 0，得到 {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size 必须 > 0，得到 {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free: deque[int] = deque(range(num_blocks))
        self.num_allocated = 0
        self.peak_allocated = 0

    # ---- 查询 ----
    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def utilization(self) -> float:
        return self.num_allocated / self.num_blocks

    def has_free(self) -> bool:
        return len(self._free) > 0

    # ---- 分配 / 归还 ----
    def allocate(self) -> int:
        """取一个空闲块的物理块号；池满时抛 RuntimeError（Phase 3 的抢占靠它触发）。"""
        if not self._free:
            raise RuntimeError(
                f"KV cache 已满：{self.num_blocks} 块全部分配"
                f"（block_size={self.block_size}，共 {self.num_blocks * self.block_size} token）"
            )
        block_id = self._free.popleft()
        self.num_allocated += 1
        self.peak_allocated = max(self.peak_allocated, self.num_allocated)
        return block_id

    def free(self, block_ids: Iterable[int]) -> None:
        for block_id in block_ids:
            self._free.append(block_id)
            self.num_allocated -= 1

    def free_block(self, block_id: int) -> None:
        self._free.append(block_id)
        self.num_allocated -= 1


class BlockTable:
    """一条 sequence 的块映射：逻辑块号（第 i 块）→ 物理块号。

    `block_table[i]` 就是 token 区间 `[i*block_size, (i+1)*block_size)` 的物理块。
    """

    def __init__(self, block_size: int):
        self.block_size = block_size
        self._blocks: List[int] = []

    def __len__(self) -> int:
        return len(self._blocks)

    def __iter__(self) -> Iterator[int]:
        return iter(self._blocks)

    def __getitem__(self, index):
        return self._blocks[index]

    def append(self, block_id: int) -> None:
        self._blocks.append(block_id)

    def pop(self) -> int:
        return self._blocks.pop()

    def as_list(self) -> List[int]:
        return list(self._blocks)

    def clear(self) -> List[int]:
        """清空并返回被释放的物理块号列表（交给 allocator.free）。"""
        blocks = self._blocks
        self._blocks = []
        return blocks

    # ---- 容量 ----
    @property
    def capacity_tokens(self) -> int:
        return len(self._blocks) * self.block_size

    def blocks_needed(self, num_tokens: int) -> int:
        return blocks_for(num_tokens, self.block_size)

    def tokens_in_last_block(self, num_tokens: int) -> int:
        """当前序列最后一个块里实际用到的 token 数（0 表示正好填满或为空）。"""
        return num_tokens % self.block_size
