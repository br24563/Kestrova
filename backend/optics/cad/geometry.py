"""
3D vectors, rays and hit points for the CAD meshes (ray-mesh
intersection in mesh.py). Kept from the non-sequential prototype when it
was archived (git tag archive/non-sequential).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Vector3:
    """3D vector for positions and directions."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, other):
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other):
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scalar):
        return Vector3(self.x * scalar, self.y * scalar, self.z * scalar)

    def magnitude(self) -> float:
        return np.sqrt(self.x**2 + self.y**2 + self.z**2)

    def normalized(self) -> "Vector3":
        mag = self.magnitude()
        if mag < 1e-15:
            return Vector3(0, 0, 0)
        return Vector3(self.x / mag, self.y / mag, self.z / mag)

    def dot(self, other) -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    @staticmethod
    def from_array(arr: np.ndarray) -> "Vector3":
        return Vector3(arr[0], arr[1], arr[2])


@dataclass
class Ray:
    """A ray in 3D space."""

    origin: Vector3
    direction: Vector3
    intensity: float = 1.0
    wavelength: float = 550e-9
    order: int = 0  # Reflection order
    path_length: float = 0.0

    def point_at(self, t: float) -> Vector3:
        """Get point at distance t along ray."""
        return self.origin + self.direction * t


@dataclass
class HitPoint:
    """Where a ray hits an object."""

    ray: Ray
    object_id: int
    point: Vector3
    normal: Vector3
    distance: float
    inside: bool  # Are we entering or exiting
