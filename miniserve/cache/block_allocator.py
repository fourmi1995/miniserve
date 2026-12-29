"""KV cache 的块分配器（Phase 2）。

设计要点：
- 空闲块用 `deque` 管，`allocate` / `free` 都是 O(1)；
- **按需分配**：一条 sequence 只有当前块写满时才申请新块，而不是启动时按
  `max_model_len` 预占整段 —— 这是分页相对「连续预分配」省显存的根源；
- 块共享（prefix cache）需要引用计数：同一条共享前缀的物理块会被多条
  sequence 的块表同时引用，只有最后一条 release 之后才能真正回 free list。
  `refcounts` 记录每个「已分配」块的当前引用数（allocate 出来默认 1）；
  `free() / free_block()` 保持「无引用计数直接回收」的语义，仅供内部测试与
  兼容旧调用方使用，正常生命周期走 `release()`。
- 缓存的空闲块（prefix cache）：release 归零后块回 free list，但它的前缀
  条目在 PagedKVCache 里继续保留（内容还没被覆写）；直到 `allocate()` 真的
  把这个块拿走去写新内容时，通过 `on_allocate` 回调通知 pool 把旧前缀条目
  删掉。`match_prefix` 命中一个「空闲但仍有缓存」的块时用 `revive()` 把它
  从 free list 摘出来重新变为已分配（内容原样保留）。
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Iterable, Iterator, List, Optional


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
        # 每个已分配块的引用数：allocate 出来默认 1；共享块（prefix cache）会 >1。
        # 键 = 物理块号，值 = 引用计数；release 减到 0 时才回 free list。
        self.refcounts: dict[int, int] = {}
        self.num_allocated = 0
        self.peak_allocated = 0
        # 块被真正拿去重用时的回调（prefix cache 用它清掉旧前缀条目）
        self._on_allocate: Optional[Callable[[int], None]] = None

    def set_on_allocate(self, callback: Optional[Callable[[int], None]]) -> None:
        self._on_allocate = callback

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
        # 通知上层：这个块即将被覆写，旧的前缀缓存条目必须失效
        if self._on_allocate is not None:
            self._on_allocate(block_id)
        self.num_allocated += 1
        self.peak_allocated = max(self.peak_allocated, self.num_allocated)
        self.refcounts[block_id] = 1
        return block_id

    def revive(self, block_id: int) -> None:
        """把一个仍带缓存内容的空闲块重新标成已分配（prefix cache 命中）。

        与 allocate() 的区别：不走 free list 的「即将被覆写」通知（内容要保留），
        只把它从 free list 摘出来、引用计数置 1。若块当前已经在已分配集合里
        直接报错（调用方应先判断走 retain）。
        """
        if block_id in self.refcounts:
            raise ValueError(f"revive: 块 {block_id} 仍被引用，应使用 retain")
        try:
            self._free.remove(block_id)
        except ValueError as exc:
            raise ValueError(f"revive: 块 {block_id} 不在空闲池中") from exc
        self.refcounts[block_id] = 1
        self.num_allocated += 1
        self.peak_allocated = max(self.peak_allocated, self.num_allocated)

    def retain(self, block_id: int) -> None:
        """给共享块加一次引用（prefix cache 命中时由 PagedKVCache.match_prefix 调）。

        设计理由：一条物理块可能同时出现在多条 sequence 的 block_table 里，
        只有所有者都 free 之后块才能回池，否则后进来的 sequence 会读到被
        覆写的 KV。
        """
        if block_id not in self.refcounts:
            raise ValueError(f"retain: 块 {block_id} 未分配或已释放")
        self.refcounts[block_id] += 1

    def release(self, block_id: int) -> None:
        """减一次引用；减到 0 才真正回 free list（并从 refcounts 移除）。"""
        if block_id not in self.refcounts:
            raise ValueError(f"release: 块 {block_id} 未分配或已释放")
        self.refcounts[block_id] -= 1
        if self.refcounts[block_id] == 0:
            del self.refcounts[block_id]
            self._free.append(block_id)
            self.num_allocated -= 1

    def free(self, block_ids: Iterable[int]) -> None:
        """无引用计数回收（仅供内部测试 / 旧调用方兼容；正常释放走 release）。"""
        for block_id in block_ids:
            self.refcounts.pop(block_id, None)
            self._free.append(block_id)
            self.num_allocated -= 1

    def free_block(self, block_id: int) -> None:
        """free 的单块版本，语义同上（无引用计数直接回收）。"""
        self.refcounts.pop(block_id, None)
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
