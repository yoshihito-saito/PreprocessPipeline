"""Phy plugin: choose nearby channels by physical XYZ distance.

TeraSort writes the unfolded (x + z, y) view to channel_positions.npy so Phy's
probe layout stays two-dimensional. Phy also uses those positions to pick the
"closest channels" shown for a template and its waveforms. When the export
also has channel_positions_3d.npy, this plugin makes that selection use the
physical XYZ distance instead, so a contact on the opposite face of a
double-sided shank is ranked by its true separation. The probe layout drawn by
Phy is unchanged. Copy this file next to recluster.py in ~/.phy/plugins and
list "PhysicalNeighbors" in ~/.phy/phy_config.py.
"""
from pathlib import Path
import logging

import numpy as np
from phy import IPlugin

logger = logging.getLogger('phy')


def physical_closest_channels(physical, unfolded):
    """Return a get_closest_channels replacement bound to one export."""
    physical = np.asarray(physical, np.float64)
    unfolded = np.asarray(unfolded)

    def get_closest_channels(channel_positions, channel_index, n=None):
        positions = np.asarray(channel_positions)
        if positions.shape == unfolded.shape and np.array_equal(positions, unfolded):
            positions = physical
        distance = np.sum((positions - positions[channel_index]) ** 2, axis=1)
        distance[channel_index] = -1.  # reference channel first, as Phy asserts
        out = np.lexsort((np.arange(len(distance)), distance))
        return out[:n] if n else out
    return get_closest_channels


class PhysicalNeighbors(IPlugin):
    def attach_to_controller(self, controller):
        model = controller.model
        path = Path(model.dir_path) / 'channel_positions_3d.npy'
        if not path.is_file():
            return
        physical = np.load(path)
        if physical.shape != (len(model.channel_positions), 3):
            logger.warning("Ignoring channel_positions_3d.npy with an unexpected shape.")
            return
        closest = physical_closest_channels(physical, model.channel_positions)
        import phylib.io.model as phylib_model
        phylib_model.get_closest_channels = closest
        try:
            import phy.apps.template.gui as template_gui
            template_gui.get_closest_channels = closest
        except ImportError:  # pragma: no cover
            pass
        logger.info("Nearby channels use physical XYZ distance from channel_positions_3d.npy.")
