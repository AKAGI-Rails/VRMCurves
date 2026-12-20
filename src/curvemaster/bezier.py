"""Bezier curve utilities"""
import numpy as np
import numpy.typing as npt

class CubicBezier:
    """
    A cubic Bezier curve.
    """
    def __init__(self, p0:npt.NDArray[np.float64], p1:npt.NDArray[np.float64], p2:npt.NDArray[np.float64], p3:npt.NDArray[np.float64]):
        self.set(p0, p1, p2, p3)

    def set(self, p0:npt.NDArray[np.float64], p1:npt.NDArray[np.float64], p2:npt.NDArray[np.float64], p3:npt.NDArray[np.float64]):
        """Set the control points of the cubic Bezier curve."""
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3

    def pos(self, t: float):
        """Evaluate the cubic Bezier curve at parameter t (0 <= t <= 1)"""
        u = 1 - t
        return (u**3) * self.p0 + 3*(u**2)*t * self.p1 + 3*u*(t**2) * self.p2 + (t**3) * self.p3

    def prime(self, t: float):
        """Evaluate the derivative of the cubic Bezier curve at parameter t (0 <= t <= 1)"""
        u = 1 - t
        return 3*(u**2) * (self.p1 - self.p0) + 6*u*t * (self.p2 - self.p1) + 3*(t**2) * (self.p3 - self.p2)

    def second_prime(self, t: float):
        """Evaluate the second derivative of the cubic Bezier curve at parameter t (0 <= t <= 1)"""
        u = 1 - t
        return 6*u * (self.p2 - 2*self.p1 + self.p0) + 6*t * (self.p3 - 2*self.p2 + self.p1)

    def curvature(self, t: float):
        """Evaluate the curvature of the cubic Bezier curve at parameter t (0 <= t <= 1)"""
        d1 = self.prime(t)
        d2 = self.second_prime(t)
        return np.linalg.norm(np.cross(d1, d2)) / (np.linalg.norm(d1)**3)
    