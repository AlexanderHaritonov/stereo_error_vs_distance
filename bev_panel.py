"""BEV panel of one cached frame: stereo points in color, LiDAR points over them."""
from bev import draw_bev_panel
from constants import MAX_RELATIVE_JUMP
from depth_cache import CachedFrame
from point_cloud import depth_to_points, filter_points_for_bev
from stereo_error import SKIP_COLS


def draw_frame_bev(cached: CachedFrame, P, label="stereo depth BEV"):
    """P: 3x4 projection matrix of the left camera."""
    lidar = depth_to_points(cached.lidar_depth(), P)

    z = cached.stereo_depth()
    z[:, :SKIP_COLS] = 0
    stereo = depth_to_points(z, P)
    keep = filter_points_for_bev(stereo, max_relative_jump=MAX_RELATIVE_JUMP)
    return draw_bev_panel(stereo[keep], label, lidar[filter_points_for_bev(lidar)])
