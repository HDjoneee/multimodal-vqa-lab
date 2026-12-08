"""Seekable HTTP Range reader for selected members of the official GQA ZIP.

The Stanford questions archive is about 1.4 GB and contains many splits. This
reader lets zipfile fetch only the balanced train/validation members needed by
our subset experiment. Every fetched range is checked against Content-Range.
"""

from __future__ import annotations

import io
import time
from collections import OrderedDict

import requests


class HTTPRangeReader(io.RawIOBase):
    def __init__(self, url: str, block_size: int = 4 << 20, cache_blocks: int = 3):
        self.url = url
        self.block_size = block_size
        self.cache_blocks = cache_blocks
        self.session = requests.Session()
        response = self.session.head(url, timeout=45, allow_redirects=True)
        response.raise_for_status()
        self.size = int(response.headers["Content-Length"])
        if response.headers.get("Accept-Ranges", "").lower() != "bytes":
            raise OSError("Server does not support HTTP byte ranges")
        self.position = 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.size
        elif whence != io.SEEK_SET:
            raise ValueError("Invalid seek mode")
        if offset < 0 or offset > self.size:
            raise ValueError("Seek outside remote file")
        self.position = offset
        return offset

    def _block(self, index: int) -> bytes:
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        start = index * self.block_size
        end = min(start + self.block_size, self.size) - 1
        expected = f"bytes {start}-{end}/{self.size}"
        last_error = None
        for attempt in range(4):
            try:
                response = self.session.get(
                    self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=90,
                )
                response.raise_for_status()
                received = response.headers.get("Content-Range", "")
                if response.status_code != 206 or received != expected:
                    raise OSError(f"Unexpected Content-Range: {received!r}; wanted {expected!r}")
                if len(response.content) != end - start + 1:
                    raise OSError("Incomplete HTTP range response")
                self.cache[index] = response.content
                if len(self.cache) > self.cache_blocks:
                    self.cache.popitem(last=False)
                return response.content
            except (requests.RequestException, OSError) as error:
                last_error = error
                time.sleep(0.5 * (attempt + 1))
        raise OSError(f"Could not read remote ZIP range {start}-{end}") from last_error

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = self.size - self.position
        remaining = min(size, self.size - self.position)
        parts = []
        while remaining:
            index, offset = divmod(self.position, self.block_size)
            block = self._block(index)
            part = block[offset:offset + remaining]
            parts.append(part)
            self.position += len(part)
            remaining -= len(part)
        return b"".join(parts)

    def close(self) -> None:
        self.cache.clear()
        self.session.close()
        super().close()
