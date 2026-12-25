"""N-body gravitational simulation written in strict typed Python for py-rs."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Body:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    mass: float

    def kinetic_energy(self) -> float:
        return 0.5 * self.mass * (self.vx * self.vx + self.vy * self.vy + self.vz * self.vz)


def simulate_energy(steps: int, dt: float) -> float:
    bodies: list[Body] = [
        Body(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 39.47841760435743),
        Body(
            4.8414314424647209,
            -1.1603200440274284,
            -0.1036220444711231,
            0.606326,
            2.811986,
            -0.025218,
            0.0377,
        ),
        Body(
            8.34336671824458,
            4.124798564124305,
            -0.4035234171143214,
            -1.01053,
            1.82566,
            0.008415,
            0.01128,
        ),
        Body(
            12.89436956213913,
            -15.11115140169863,
            -0.2233075788926557,
            1.08279,
            0.86871,
            -0.01083,
            0.00172,
        ),
    ]
    n = len(bodies)
    for _step in range(steps):
        for i in range(n):
            for j in range(i + 1, n):
                dx = bodies[i].x - bodies[j].x
                dy = bodies[i].y - bodies[j].y
                dz = bodies[i].z - bodies[j].z
                d2 = dx * dx + dy * dy + dz * dz + 1e-12
                mag = dt / (d2 * math.sqrt(d2))
                bodies[i].vx -= dx * bodies[j].mass * mag
                bodies[i].vy -= dy * bodies[j].mass * mag
                bodies[i].vz -= dz * bodies[j].mass * mag
                bodies[j].vx += dx * bodies[i].mass * mag
                bodies[j].vy += dy * bodies[i].mass * mag
                bodies[j].vz += dz * bodies[i].mass * mag
        for i in range(n):
            bodies[i].x += dt * bodies[i].vx
            bodies[i].y += dt * bodies[i].vy
            bodies[i].z += dt * bodies[i].vz

    energy: float = 0.0
    for i in range(n):
        bi = bodies[i]
        energy += bi.kinetic_energy()
        for j in range(i + 1, n):
            bj = bodies[j]
            dx = bi.x - bj.x
            dy = bi.y - bj.y
            dz = bi.z - bj.z
            energy -= (bi.mass * bj.mass) / math.sqrt(dx * dx + dy * dy + dz * dz + 1e-12)
    return energy
