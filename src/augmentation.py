import numpy as np
from scipy.ndimage import rotate, zoom
from scipy.spatial.transform import Rotation


def resize_nd_array(image, new_size: list[int]):
    """Resize a 3D array (e.g. a volumetric image/scan stack) to an arbitrary
    target shape.

    A per-axis zoom factor is computed as ``new_size / image.shape`` and
    passed to ``scipy.ndimage.zoom``, which resamples the array with spline
    interpolation -- voxel values are interpolated, not just cropped/padded.

    Args:
        image: 3D numpy array (volume/image stack) to resize.
        new_size: target shape, e.g. ``[depth, height, width]``.

    Returns:
        numpy array with shape equal to ``new_size``.
    """
    real_resize_factor = np.array(new_size) / np.array(list(image.shape))
    image = zoom(image, real_resize_factor)
    return image

def rotate_nd_array(image, rot_angle: float, rot_axis: list[int]):
    """Randomly rotate a 3D volume in-plane about one of a set of candidate
    axes.

    One axis is drawn uniformly at random from ``rot_axis`` and one angle is
    drawn uniformly at random from ``rot_angle`` (both are candidate lists,
    not single values, despite the parameter names). The volume is
    axis-swapped so the chosen axis becomes axis 0, every 2D slice along that
    axis is rotated in-plane by ``-angle`` degrees with
    ``scipy.ndimage.rotate(reshape=False)`` (so each slice keeps its
    original shape), and the axes are swapped back.

    Args:
        image: 3D numpy array (volume/image stack) to rotate.
        rot_angle: sequence of candidate rotation angles in degrees; one
            entry is selected at random via ``numpy.random.choice``.
        rot_axis: sequence of candidate axis indices (0, 1 or 2); one entry
            is selected at random and used as the axis each 2D slice is
            taken perpendicular to.

    Returns:
        Rotated volume as a ``uint8`` numpy array, same shape as ``image``.
    """
    rot_axis = np.random.choice(rot_axis)
    angle = np.random.choice(rot_angle)
    output = []
    image = np.swapaxes(image, axis1=0, axis2=rot_axis)
    for slice in image:
        output.append(rotate(slice, -angle, reshape=False))
    output = np.array(output, dtype="uint8")
    output = np.swapaxes(output, axis1=0, axis2=rot_axis)    
    return output

def rotate_landmarks(landmarks, angle: float, rot_axis: int, max_size: list[int]):
    """Rotate 3D landmark coordinates about the volume's center point.

    The center used for every landmark is ``(max_size - 1) / 2``, the same
    center ``scipy.ndimage.rotate`` uses for the image. Each landmark is translated so that center is the origin,
    rotated by ``angle`` degrees about the axis selected by ``rot_axis``
    using ``scipy.spatial.transform.Rotation.from_rotvec``, then translated
    back.

    ``rot_axis`` selects the rotation-axis vector:

    - ``0`` -> rotates about the x-axis, in the negative direction
      (``[-1, 0, 0]``)
    - ``1`` -> rotates about the y-axis (``[0, 1, 0]``)
    - ``2`` -> rotates about the z-axis (``[0, 0, 1]``)

    (axis ``0`` is inverted relative to ``1``/``2`` so it matches the
    ``-angle`` convention ``rotate_nd_array``/``rotate_3d_with_landmarks``
    use on the image side.)

    Args:
        landmarks: array-like of shape ``(N, 3)`` with landmark
            ``[x, y, z]`` coordinates.
        angle: rotation angle in degrees -- a single value, unlike
            ``rotate_nd_array``'s ``rot_angle`` candidate list.
        rot_axis: integer ``0``, ``1`` or ``2`` selecting the rotation axis
            (see above).
        max_size: the ``[x, y, z]`` shape of the volume the landmarks
            belong to, used to find the rotation center.

    Returns:
        numpy array of shape ``(N, 3)`` with the rotated landmark
        coordinates. The input ``landmarks`` are left unchanged.
    """
    center = (np.array(max_size) - 1) / 2
    new_landmakrs = []
    for ld in np.array(landmarks, dtype=float).reshape(-1, 3):
        rotation_radians = np.radians(angle)
        if rot_axis == 0:
            rotation_axis = np.array([-1, 0, 0])
        if rot_axis == 1:
            rotation_axis = np.array([0, 1, 0])
        if rot_axis == 2:
            rotation_axis = np.array([0, 0, 1])

        rotation_vector = rotation_radians * rotation_axis
        rotation = Rotation.from_rotvec(rotation_vector)
        rotated_vec = rotation.apply(ld - center) + center
        new_landmakrs.append(rotated_vec)

    return np.array(new_landmakrs)

def rotate_3d_with_landmarks(image, landmarks, rot_angle: float, rot_axis: list[int]):
    """Rotate a 3D volume and its landmarks together, keeping both aligned.

    Used for landmark-detection training, where the ground-truth landmark
    coordinates must be transformed the same way as the image. One axis is
    drawn at random from ``rot_axis`` and one angle at random from
    ``rot_angle`` (the same random-draw logic as ``rotate_nd_array``, but
    duplicated inline here rather than calling it), and the image is rotated
    exactly as ``rotate_nd_array`` does. The landmarks are then rotated with
    ``rotate_landmarks`` using that same angle/axis and the original image
    shape, so non-cubic volumes stay aligned too.

    Args:
        image: 3D numpy array (volume/image stack) to rotate.
        landmarks: array-like of shape ``(N, 3)`` with landmark
            ``[x, y, z]`` coordinates, aligned to ``image``.
        rot_angle: sequence of candidate rotation angles in degrees.
        rot_axis: sequence of candidate axis indices (0, 1 or 2).

    Returns:
        Tuple ``(rotated_image, rotated_landmarks)``: ``rotated_image`` is a
        ``uint8`` numpy array the same shape as ``image``; ``rotated_landmarks``
        is a numpy array of shape ``(N, 3)``.
    """
    rot_axis = np.random.choice(rot_axis)
    angle = np.random.choice(rot_angle)
    max_size = image.shape
    output = []
    image = np.swapaxes(image, axis1=0, axis2=rot_axis)
    for slice in image:
        output.append(rotate(slice, -angle, reshape=False))
    output = np.array(output, dtype="uint8")
    output = np.swapaxes(output, axis1=0, axis2=rot_axis)

    new_landmakrs = rotate_landmarks(landmarks, angle, rot_axis, max_size)
    
    return output, new_landmakrs

def pad_3d(images_3d, x_padd=0, y_padd=0, z_padd=0):
    """Pad a 3D array with zero-valued voxels on both sides of every axis.

    Args:
        images_3d: 3D numpy array of shape ``(height, width, depth)`` to
            pad.
        x_padd: padding added on both sides of axis 0 (height).
        y_padd: padding added on both sides of axis 1 (width).
        z_padd: padding added on both sides of axis 2 (depth).

    Returns:
        New zero-padded numpy array of shape
        ``(height+2*x_padd, width+2*y_padd, depth+2*z_padd)`` (``float64``,
        from ``np.zeros``) with the original data in the center.
    """
    height, width, depth = images_3d.shape

    xi = x_padd
    xf = xi + height
    yi = y_padd
    yf = yi + width
    zi = z_padd
    zf = zi + depth

    new_image = np.zeros((height+(x_padd*2), width+(y_padd*2), depth+(z_padd*2)))
    new_image[xi:xf, yi:yf, zi:zf] = images_3d
    return new_image

def padd_3d_landmarks(landmarks, x_padd, y_padd, z_padd):
    """Shift landmark coordinates to match a volume padded with ``pad_3d``.

    Args:
        landmarks: array-like reshapeable to ``(N, 3)`` landmark
            coordinates.
        x_padd: offset added to each landmark's first coordinate.
        y_padd: offset added to each landmark's second coordinate.
        z_padd: offset added to each landmark's third coordinate.

    Returns:
        numpy array of shape ``(N, 3)`` with the shifted coordinates.
    """
    return np.array(landmarks).reshape(-1, 3) + np.array([x_padd, y_padd, z_padd])

def _resize_landmarks(landmarks, old_size, new_size):
    """Rescale landmarks to match ``resize_nd_array``.

    ``scipy.ndimage.zoom`` maps the first and last voxel of each axis onto
    the first and last voxel of the output, so the coordinate scale is
    ``(new - 1) / (old - 1)`` rather than ``new / old``.
    """
    old_size = np.array(old_size)
    new_size = np.array(new_size)
    return landmarks * (new_size - 1) / np.maximum(old_size - 1, 1)

def random_padding(image,
                   landmarks=None,
                   min_x_padding=0,
                   max_x_padding=25,
                   min_y_padding=0,
                   max_y_padding=25,
                   min_z_padding=0,
                   max_z_padding=25):
    """Apply random zero-padding, then resize a 3D volume to a fixed
    ``(128, 128, 128)`` shape, adjusting landmark coordinates to match.

    Padding amounts are drawn independently per axis via
    ``numpy.random.randint`` and applied with ``pad_3d``.

    Args:
        image: 3D numpy array (volume/image stack) to pad and resize.
        landmarks: optional array-like reshapeable to ``(N, 3)`` landmark
            coordinates, aligned to ``image``.
        min_x_padding: lower bound (inclusive) for the axis 0 padding.
        max_x_padding: upper bound (exclusive) for the axis 0 padding.
        min_y_padding: lower bound (inclusive) for the axis 1 padding.
        max_y_padding: upper bound (exclusive) for the axis 1 padding.
        min_z_padding: lower bound (inclusive) for the axis 2 padding.
        max_z_padding: upper bound (exclusive) for the axis 2 padding.

    Returns:
        Tuple ``(new_image, new_landmarks)``: a ``(128, 128, 128)`` volume
        and an ``(N, 3)`` array of adjusted landmark coordinates, or
        ``None`` in its place when no landmarks were given.
    """
    paddx = np.random.randint(min_x_padding, max_x_padding)
    paddy = np.random.randint(min_y_padding, max_y_padding)
    paddz = np.random.randint(min_z_padding, max_z_padding)

    output_size = [128, 128, 128]
    padded = pad_3d(image, paddx, paddy, paddz)
    new_image = resize_nd_array(padded, output_size)

    if landmarks is None:
        return new_image, None

    new_landmarks = padd_3d_landmarks(landmarks, paddx, paddy, paddz)
    new_landmarks = _resize_landmarks(new_landmarks, padded.shape, output_size)

    return new_image, new_landmarks

def random_padding_with_landmark(image, landmarks, output_size: list[int] = [-1, -1, -1]):
    """Apply random zero-padding (0-24 voxels per axis) then resize a 3D
    volume to ``output_size``, adjusting landmark coordinates to match.

    Like ``random_padding``, except the padding range is fixed and the
    output shape defaults to the input image's own shape.

    Args:
        image: 3D numpy array (volume/image stack) to pad and resize.
        landmarks: array-like reshapeable to ``(N, 3)`` landmark
            coordinates, aligned to ``image``.
        output_size: target ``[x, y, z]`` shape after padding and resizing;
            the sentinel ``[-1, -1, -1]`` (default) means "use
            ``image.shape``".

    Returns:
        Tuple ``(new_image, new_landmarks)``: ``new_image`` is a numpy
        array of shape ``output_size``; ``new_landmarks`` is a numpy array
        of shape ``(N, 3)`` with coordinates shifted and rescaled to match.
    """
    paddx = np.random.randint(0, 25)
    paddy = np.random.randint(0, 25)
    paddz = np.random.randint(0, 25)

    if list(output_size) == [-1, -1, -1]:
        output_size = image.shape

    padded = pad_3d(image, paddx, paddy, paddz)
    new_image = resize_nd_array(padded, output_size)

    new_landmarks = padd_3d_landmarks(landmarks, paddx, paddy, paddz)
    new_landmarks = _resize_landmarks(new_landmarks, padded.shape, output_size)

    return new_image, new_landmarks
