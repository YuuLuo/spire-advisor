"""Bounded disconnected-session retention; caller owns the inference lock."""
from collections import OrderedDict
import hmac
import secrets
import time


class ResumeStore:
    def __init__(self, capacity=2, ttl=30):
        self.capacity = capacity
        self.ttl = ttl
        self.entries = OrderedDict()

    def new_id(self):
        return secrets.token_urlsafe(32)

    def expire(self, valid):
        now = time.monotonic()
        for ident, (account, digest, until, engine) in list(self.entries.items()):
            if until <= now or not valid(account, digest):
                self.entries.pop(ident)
                engine.close()

    def take(self, ident, account, digest):
        if not isinstance(ident, str) or len(ident) > 64:
            return None
        row = self.entries.get(ident)
        if row is None:
            return None
        owner, expected, until, engine = row
        if owner != account or not hmac.compare_digest(digest, expected):
            return None
        self.entries.pop(ident)
        if until <= time.monotonic():
            engine.close()
            return None
        return engine

    def put(self, ident, account, digest, engine):
        if not self.capacity:
            engine.close()
            return
        while len(self.entries) >= self.capacity:
            _, (_, _, _, evicted) = self.entries.popitem(last=False)
            evicted.close()
        self.entries[ident] = (account, digest, time.monotonic() + self.ttl, engine)

    def clear(self):
        for _, _, _, engine in self.entries.values():
            engine.close()
        self.entries.clear()
