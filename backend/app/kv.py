"""Tiny key-value store with TTL. Redis when REDIS_URL is set, in-memory otherwise (local dev/tests)."""
import time

from . import config


class MemoryKV:
    def __init__(self):
        self.d: dict[str, tuple[str, float]] = {}

    def set(self, k: str, v: str, ttl: int):
        self.d[k] = (v, time.time() + ttl)

    def get(self, k: str):
        x = self.d.get(k)
        if not x:
            return None
        if x[1] <= time.time():
            self.d.pop(k, None)
            return None
        return x[0]

    def delete(self, k: str):
        self.d.pop(k, None)

    def ttl(self, k: str):
        x = self.d.get(k)
        return max(0, int(x[1] - time.time())) if x else None


class RedisKV:
    def __init__(self, url: str):
        import redis
        self.r = redis.Redis.from_url(url, decode_responses=True)

    def set(self, k, v, ttl):
        self.r.set(k, v, ex=ttl)

    def get(self, k):
        return self.r.get(k)

    def delete(self, k):
        self.r.delete(k)

    def ttl(self, k):
        t = self.r.ttl(k)
        return t if t >= 0 else None


kv = RedisKV(config.REDIS_URL) if config.REDIS_URL else MemoryKV()
