"""The order of axes and planes, and the pore phase. Volumes are (z, y, x)."""

AXES = (0, 1, 2)
AXIS_NAMES = ("z", "y", "x")
# PLANES[axis] is the plane normal to that axis.
PLANES = ("xy", "xz", "yz")
# The planes whose rows are z, from the coating surface down to the substrate.
SIDE_PLANES = ("xz", "yz")
PLANE_DIRECTIONS = {"xy": ("y", "x"), "xz": ("z", "x"), "yz": ("z", "y")}
# "zy" is the slope dz/dy.
SLOPE_AXES = {"zy": (0, 1), "zx": (0, 2), "yx": (1, 2)}
PORE_PHASE = 0
