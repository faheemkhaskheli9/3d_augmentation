# 3d_augmentation

Data-augmentation helpers for 3D volumetric data (e.g. medical-imaging stacks
such as CT/MRI scans) and the 3D landmark coordinates that go with them. Each
function is a standalone numpy/scipy transform meant to be composed into a
training-time augmentation pipeline for volume- or landmark-based models.

All functions live in `src/augmentation.py`.

## Augmentation functions

| Function | What it does |
| --- | --- |
| `resize_nd_array(image, new_size)` | Resizes a 3D volume to an arbitrary target shape via `scipy.ndimage.zoom` (spline-interpolated resampling, not a crop/pad). |
| `rotate_nd_array(image, rot_angle, rot_axis)` | Picks one axis and one angle at random from the given candidate lists and rotates the volume in-plane, slice by slice, about that axis. |
| `rotate_landmarks(landmarks, angle, rot_axis, max_size)` | Rotates 3D landmark coordinates by a single angle about one axis (0/1/2), around the center of a volume of shape `max_size`. |
| `rotate_3d_with_landmarks(image, landmarks, rot_angle, rot_axis)` | Runs the same random rotation as `rotate_nd_array` on a volume and applies the matching rotation to its landmarks via `rotate_landmarks`, so both stay aligned. |
| `pad_3d(images_3d, x_padd, y_padd, z_padd)` | Zero-pads a 3D volume on both sides of each axis (`x_padd` on axis 0, `y_padd` on axis 1, `z_padd` on axis 2). |
| `padd_3d_landmarks(landmarks, x_padd, y_padd, z_padd)` | Shifts landmarks by the same padding amounts, so they match a volume padded with `pad_3d`. |
| `random_padding(image, landmarks=None, ...)` | Pads each axis by a random amount (range configurable per axis), resizes to `(128, 128, 128)`, and adjusts the landmarks to match. Returns `(image, landmarks)`; landmarks are `None` if none were given. |
| `random_padding_with_landmark(image, landmarks, output_size=[-1, -1, -1])` | Pads each axis by a random 0-24 voxels, resizes to `output_size` (defaults to the input's own shape), and adjusts the landmarks to match. |

See each function's docstring in `src/augmentation.py` for exact parameter
shapes, return shapes, and the rotation-axis/padding-axis conventions used.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
pytest tests/
```

## License

[MIT](LICENSE)
