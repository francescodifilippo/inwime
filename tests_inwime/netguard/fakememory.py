"""Test-only stand-in for the application-memory probe of the capacity plan (#42).

Loaded by sitecustomize.py when INWIME_FAKE_MEMORY_BYTES is set: the application memory available
the probe reports, in bytes, without any cgroup limit; `unknown` reports a budget that cannot be
measured, as the real probe does under a cgroup limit whose usage is unreadable.
"""
import os


def memory(root='/', group=None):
    value = os.environ['INWIME_FAKE_MEMORY_BYTES']
    available = None if value == 'unknown' else int(value)
    return dict(cgroup=dict(version=2, path='/fake', effective_memory_max=None, memory_limit='unlimited',
                            headroom_bytes=None),
                application_available_bytes=available,
                application_available_upper_bound_bytes=available)


def install():
    import inwime.probe
    inwime.probe.memory = memory
