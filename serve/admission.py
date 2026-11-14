"""Bounded advisory prefix/work hints. Native prefix validation remains authoritative."""
from collections import OrderedDict
import threading
import time


class AdmissionHints:
    BLOCK = 64

    def __init__(self, ttl_s, cap=262144):
        self.ttl_s = max(0.0, float(ttl_s))
        self.cap = max(1, int(cap))
        self.blocks = OrderedDict()
        self.lock = threading.Lock()

    def note(self, ids, now=None):
        now = time.monotonic() if now is None else now
        expiry = now + self.ttl_s if self.ttl_s else float("inf")
        chain = 0
        with self.lock:
            for start in range(0, len(ids) - self.BLOCK + 1, self.BLOCK):
                chain = hash((chain, tuple(ids[start:start + self.BLOCK])))
                self.blocks[chain] = expiry
                self.blocks.move_to_end(chain)
                while len(self.blocks) > self.cap:
                    self.blocks.popitem(last=False)

    def matched(self, ids, now=None):
        now = time.monotonic() if now is None else now
        chain, count = 0, 0
        with self.lock:
            for start in range(0, len(ids) - self.BLOCK + 1, self.BLOCK):
                chain = hash((chain, tuple(ids[start:start + self.BLOCK])))
                if self.blocks.get(chain, 0) <= now:
                    break
                count = start + self.BLOCK
        return count

    @staticmethod
    def turn(waiters, entry, epoch, now=None):
        """Known short work first; aged requests and yielded-reader epochs bound unfairness."""
        if not waiters:
            return True
        now = time.monotonic() if now is None else now
        eligible = [e for e in waiters if len(e) < 3 or e[2] is None or epoch > e[2] or len(waiters) == 1]
        eligible = eligible or waiters  # All remaining readers yielded: one must be allowed to resume.
        aged = [e for e in eligible if len(e) > 1 and now - e[1] >= 30]
        if aged:
            winner = min(aged, key=lambda e: e[1])
        else:
            winner = min(eligible, key=lambda e: (e[0], e[1] if len(e) > 1 else now))
        return winner is entry


class SlotAdmissionTurns:
    """Caller holds the engine condition. A yielded decoder goes after the turns already waiting."""
    def __init__(self):
        self.serial = 0
        self.waiters = []

    def enter(self, work, started, after=None):
        self.serial += 1
        ticket = [work, started, self.serial, after]
        self.waiters.append(ticket)
        return ticket

    def leave(self, ticket):
        self.waiters[:] = [entry for entry in self.waiters if entry is not ticket]

    def turn(self, ticket, now=None):
        now = time.monotonic() if now is None else now
        eligible = [entry for entry in self.waiters if entry[3] is None or
                    not any(other is not entry and other[2] <= entry[3] for other in self.waiters)]
        if not eligible:
            return False
        aged = [entry for entry in eligible if now - entry[1] >= 30]
        winner = min(aged, key=lambda entry: (entry[1], entry[2])) if aged else min(
            eligible, key=lambda entry: (entry[0], entry[1], entry[2]))
        return winner is ticket
