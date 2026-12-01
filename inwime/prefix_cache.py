"""Prefix KV cache with a single slot (ADR 0001, "Riuso del prefisso KV"; #47).

The slot keeps one session of the Percorso additivo between requests, together with the
compatibility key of what it holds. A request under the same key brings the session to its
tokens with `extend_to`: the published positions that match its tokens exactly are kept, the
rest is truncated (published before anything is written) and computed, so the result has the
bits of a prefill from zero. The key never says that two requests belong to one conversation:
only the exact match of their tokens decides what is reused, and only under an equal key.
"""


class PrefixSlot:
    """One slot over the sessions `open_session()` creates, all on the caller's thread."""

    def __init__(self, open_session):
        self.open_session = open_session
        self.session = self.key = None
        self.reused = 0             # positions the last `extend_to` kept from the slot

    def acquire(self):
        """The slot's session, opened if the slot holds none."""
        if self.session is None:
            self.session = self.open_session()
        return self.session

    def extend_to(self, key, tokens, *, cancel_event=None, trace=None):
        """Bring the slot to `tokens` under `key` and return the result of their last position."""
        if self.session is None:
            self.acquire()
        elif key != self.key:
            # Eviction: what another key left is invalidated, published before anything is written.
            self.session.truncate(0)
        self.key = key
        self.reused = self.session.kept(tokens)
        return self.session.extend_to(tokens, cancel_event=cancel_event, trace=trace)

    @property
    def retained_bytes(self):
        """The memory the slot keeps between requests: the plan of its session, else nothing."""
        return 0 if self.session is None else self.session.plan.total

    def release(self):
        """Close the session: the slot holds nothing and retains no memory."""
        if self.session is not None:
            self.session.close()
        self.session = self.key = None
