"""k-space <-> image conversion with ONE convention for the whole project.

Convention (Nishimura ch. 2.2 / 5.7, "centered" DFT):
- k-space is stored CENTERED: row i is ky = (i - Ny//2) * dky and column m is
  kx = (m - Nx//2) * dkx, so k = 0 (DC) sits at [Ny//2, Nx//2] = [51, 43].
  This is the order the PyPulseq sequence actually acquires the data in.
- Image pixel [r, c] is at y = (r - Ny//2) * dy, x = (c - Nx//2) * dx, so the
  scanner's isocenter is pixel [51, 43].

The shifts are needed because np.fft puts DC at index 0. For odd sizes
(Ny = 103) fftshift and ifftshift are different, so always use these helpers
instead of writing the shifts by hand.
"""

import numpy as np

AXES = (-2, -1)


def kspace_to_image(kspace):
    """Centered k-space (..., Ny, Nx) -> complex image (..., Ny, Nx)."""
    k = np.fft.ifftshift(kspace, axes=AXES)
    return np.fft.fftshift(np.fft.ifft2(k, axes=AXES, norm="ortho"), axes=AXES)


def image_to_kspace(image):
    """Complex image (..., Ny, Nx) -> centered k-space (..., Ny, Nx)."""
    im = np.fft.ifftshift(image, axes=AXES)
    return np.fft.fftshift(np.fft.fft2(im, axes=AXES, norm="ortho"), axes=AXES)
