"""Semantic surface names shared by geometry and material profiles."""

SHELL_TAGS = frozenset(
    {"carpet", "dashboard_trim", "door_panel", "glass_windshield", "glass_side_rear", "headliner"}
)
SURFACE_TAGS = SHELL_TAGS | {"seat_fabric", "seat_leather", "occupant"}
