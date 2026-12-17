"""
Earth-Moon command delay buffer and reusable RTT / jitter / drop emulator.

Standard-library + NumPy only. ``LatencyCommChannel`` is shared by the MuJoCo
sandbox and the ROS 2 / STP bridges.
"""

from __future__ import annotations

import bisect
import collections
import heapq
import itertools
import math
import random
from typing import Any, Deque, List, Optional, Tuple

from .config import LATENCY_MAX
from .state import CommsStatus, OperatorInput


class CommandDelayBuffer:
    """
    Timestamped ring buffer emulating the Earth-Moon command uplink.

    ``output(t, latency)`` returns the most recent operator input issued at or
    before ``t - latency`` (a zero input before any command has "arrived").
    ``schedule()`` exposes the already-issued-but-not-yet-executed commands so
    predictive overlays can show where queued commands will take the rover.
    # TODO(STP-ROS): swap for the ROS 2 Latency & Comm-Loss Node.
    """

    def __init__(self, max_age_s: float = LATENCY_MAX + 2.0):
        self.times: Deque[float] = collections.deque()
        self.items: Deque[OperatorInput] = collections.deque()
        self.max_age = max_age_s

    def clear(self) -> None:
        self.times.clear()
        self.items.clear()

    def push(self, t: float, op: OperatorInput) -> None:
        self.times.append(t)
        self.items.append(op)
        while len(self.times) > 2 and self.times[1] < t - self.max_age:
            self.times.popleft()
            self.items.popleft()

    def at(self, t_query: float) -> OperatorInput:
        if not self.times or self.times[0] > t_query + 1e-9:
            return OperatorInput()
        idx = bisect.bisect_right(list(self.times), t_query + 1e-9) - 1
        return self.items[max(idx, 0)]

    def output(self, t: float, latency: float) -> OperatorInput:
        return self.at(t - latency)

    def schedule(self, t: float, latency: float, n: int, dt: float) -> List[OperatorInput]:
        last = self.items[-1] if self.items else OperatorInput()
        times = list(self.times)
        out = []
        for k in range(n):
            tq = t + (k + 1) * dt - latency
            if tq >= t or not times:
                out.append(last)
            elif times[0] > tq + 1e-9:
                out.append(OperatorInput())
            else:
                idx = bisect.bisect_right(times, tq + 1e-9) - 1
                out.append(self.items[idx])
        return out

class LatencyCommChannel:
    """
    One-directional delayed link (uplink *or* downlink) with RTT, jitter,
    stochastic packet drop and Poisson comm blackouts.

    * Each message is delivered ``rtt_s / 2 + N(0, jitter_s)`` after send
      (clamped >= 0, FIFO order preserved, like an in-order DTN / CCSDS link).
    * ``drop_prob`` drops individual packets; during a blackout every packet is lost.
    * Blackouts start as a Poisson process (``blackout_rate_hz``) and last
      ``blackout_mean_s`` on average (exponential), mimicking relay handovers /
      lunar south-pole terrain masking.

    Deterministic for a given ``seed`` (reproducible trials).
    RTT range follows SCHEMA.md Section 1: 0 - 8 s.
    """

    RTT_MAX_S = 8.0

    def __init__(
        self,
        rtt_s: float = 2.6,
        jitter_s: float = 0.0,
        drop_prob: float = 0.0,
        blackout_rate_hz: float = 0.0,
        blackout_mean_s: float = 3.0,
        seed: int = 0,
    ):
        self.rng = random.Random(seed)
        self.rtt_s = 0.0
        self.set_rtt(rtt_s)
        self.jitter_s = max(0.0, float(jitter_s))
        self.drop_prob = min(max(float(drop_prob), 0.0), 1.0)
        self.blackout_rate_hz = max(0.0, float(blackout_rate_hz))
        self.blackout_mean_s = max(1e-3, float(blackout_mean_s))
        self._queue: List[Tuple[float, int, Any]] = []
        self._seq = itertools.count()
        self._last_delivery = -math.inf
        self._blackout_until = -math.inf
        self._last_t: Optional[float] = None
        self.sent = self.delivered = self.dropped = 0

    def set_rtt(self, rtt_s: float) -> None:
        self.rtt_s = min(max(float(rtt_s), 0.0), self.RTT_MAX_S)

    def _advance_blackouts(self, t: float) -> None:
        if self._last_t is None:
            self._last_t = t
            return
        dt = max(0.0, t - self._last_t)
        self._last_t = t
        if self.blackout_rate_hz <= 0.0 or t < self._blackout_until:
            return
        if self.rng.random() < 1.0 - math.exp(-self.blackout_rate_hz * dt):
            self._blackout_until = t + self.rng.expovariate(1.0 / self.blackout_mean_s)

    def in_blackout(self, t: float) -> bool:
        return t < self._blackout_until

    def send(self, t: float, msg: Any) -> bool:
        """Queue ``msg`` at sim time ``t``; returns False if it was dropped."""
        self._advance_blackouts(t)
        self.sent += 1
        if self.in_blackout(t) or self.rng.random() < self.drop_prob:
            self.dropped += 1
            return False
        delay = 0.5 * self.rtt_s
        if self.jitter_s > 0.0:
            delay = max(0.0, delay + self.rng.gauss(0.0, self.jitter_s))
        t_arr = max(t + delay, self._last_delivery)  # in-order delivery
        self._last_delivery = t_arr
        heapq.heappush(self._queue, (t_arr, next(self._seq), msg))
        return True

    def receive(self, t: float) -> List[Any]:
        """All messages whose arrival time is <= ``t`` (in send order)."""
        self._advance_blackouts(t)
        out = []
        while self._queue and self._queue[0][0] <= t + 1e-9:
            out.append(heapq.heappop(self._queue)[2])
        self.delivered += len(out)
        return out

    def status(self, t: float) -> CommsStatus:
        return CommsStatus(
            rtt_s=self.rtt_s, jitter_s=self.jitter_s, drop_prob=self.drop_prob,
            blackout=self.in_blackout(t),
            blackout_remaining_s=max(0.0, self._blackout_until - t),
            sent=self.sent, delivered=self.delivered, dropped=self.dropped, queued=len(self._queue),
        )


