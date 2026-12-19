"""Replace stamp(frame0) with a service returning a JSON object.
frame0 is the zero-based clip frame. wall_time_unix_ns is UTC Unix time
in ns sampled just before record serialization. Use monotonic time for latency.
"""
import time
def stamp(frame0):
    return dict(frame0=int(frame0),wall_time_unix_ns=time.time_ns())
