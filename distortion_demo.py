"""
Demo: lens-distortion rectification with the patched Rerun build, in the style of
`cav-rerun-export`'s `builder.add_camera()`.

This mirrors how `cav-rerun-export` logs a calibrated camera, but instead of
pre-undistorting the video with ffmpeg (the current `video.py` / `generate_undistort_maps`
path), it logs the RAW image plus the distortion coefficients on the `Pinhole`. The
patched viewer rectifies on the GPU at draw time.

Run:
    cd external/rerun
    .venv/bin/python distortion_demo.py        # writes distortion_demo.rrd
    .venv/bin/python -m rerun distortion_demo.rrd   # (or: open in the viewer)
"""

from __future__ import annotations

import numpy as np
import rerun as rr

# ---------------------------------------------------------------------------
# The user's real camera calibration, in cav-rerun-export's dict format.
# (intrinsics_matrix is row-major 3x3; distortion_* are flat keys, OpenCV order.)
# ---------------------------------------------------------------------------
CALIBRATION = {
    "intrinsics_matrix": [
        [8916.29, 0.0, 1314.38],
        [0.0, 8920.52, 1727.75],
        [0.0, 0.0, 1.0],
    ],
    "resolution_width": 2628,   # ~= 2 * cx
    "resolution_height": 3456,  # ~= 2 * cy
    # 12-coefficient OpenCV model (rational polynomial; p/s terms zero here).
    "distortion_k1": -0.453295,
    "distortion_k2": 0.0606582,
    "distortion_k3": 1.09807,
    "distortion_k4": 0.587767,
    "distortion_k5": 0.509111,
    "distortion_k6": 0.500873,
    "distortion_p1": 0.0,
    "distortion_p2": 0.0,
}


def build_distortion_vector(cal: dict) -> np.ndarray:
    """OpenCV distortion vector [k1,k2,p1,p2,k3,k4,k5,k6] from the calibration dict.

    This is the same coefficient layout `cav-rerun-export/video.py::_build_distortion_vector`
    already produces — we just hand it to Rerun instead of to ffmpeg.
    """

    def g(name: str) -> float:
        return float(cal.get(f"distortion_{name}", cal.get(name, 0.0)) or 0.0)

    k1, k2, k3, k4, k5, k6 = (g(f"k{i}") for i in range(1, 7))
    p1, p2 = g("p1"), g("p2")
    # 8-coefficient rational-polynomial form (matches the user's data: p1=p2=0).
    return np.array([k1, k2, p1, p2, k3, k4, k5, k6], dtype=np.float64)


def synthetic_checkerboard(width: int, height: int, squares: int = 16) -> np.ndarray:
    """A high-contrast checkerboard so the rectification warp is obvious.

    Stands in for a real captured frame (whose straight scene lines would bow under
    the lens). Downscaled from native for a quick demo.
    """
    sq_w = max(width // squares, 1)
    sq_h = max(height // squares, 1)
    ys, xs = np.mgrid[0:height, 0:width]
    mask = (((xs // sq_w) + (ys // sq_h)) % 2) == 0
    img = np.where(mask[..., None], np.uint8([235, 235, 235]), np.uint8([25, 25, 25]))
    return img.astype(np.uint8)


def add_camera_with_distortion(name: str, cal: dict, image: np.ndarray) -> None:
    """The `builder.add_camera()` Pinhole block, upgraded to carry lens distortion.

    BEFORE (current cav-rerun-export):
        rr.log(entity, rr.Pinhole(resolution=..., focal_length=..., principal_point=...))
        # ...and separately pre-undistort the video via ffmpeg remap maps.

    AFTER (this demo): log the distortion on the Pinhole and the RAW image; the viewer
    rectifies on the GPU. No ffmpeg undistortion step.
    """
    # Scale intrinsics to the (possibly downscaled) image we actually log,
    # exactly like builder.py does for its 1080p/4K output.
    K = np.asarray(cal["intrinsics_matrix"], dtype=np.float64).reshape(3, 3)
    native_w = int(cal["resolution_width"])
    out_h, out_w = image.shape[:2]
    scale = out_w / native_w
    K_scaled = K.copy()
    K_scaled[0, 0] *= scale  # fx
    K_scaled[1, 1] *= scale  # fy
    K_scaled[0, 2] *= scale  # cx
    K_scaled[1, 2] *= scale  # cy

    dist = build_distortion_vector(cal)

    entity = f"world/{name}/video"
    rr.log(
        entity,
        rr.Pinhole.from_opencv_calibration(
            camera_matrix=K_scaled,
            dist_coeffs=dist,
            image_size=(out_w, out_h),
            image_plane_distance=20.0,  # forwarded to Pinhole(...) via **kwargs
        ),
        static=True,
    )
    rr.log(entity, rr.Image(image), static=True)


def main() -> None:
    rr.init("distortion_demo", spawn=False)

    # Downscale the native (portrait) resolution ~5x for a snappy demo.
    out_w, out_h = 2628 // 5, 3456 // 5  # 525 x 691
    image = synthetic_checkerboard(out_w, out_h, squares=16)

    add_camera_with_distortion("sh130m-north", CALIBRATION, image)

    out = "distortion_demo.rrd"
    rr.save(out)
    print(f"wrote {out}")
    print("Open with:  .venv/bin/python -m rerun distortion_demo.rrd")
    print("In the viewer, open the 2D view rooted at world/sh130m-north/video —")
    print("the checkerboard renders rectified (straight lines bow at the edges).")


if __name__ == "__main__":
    main()
