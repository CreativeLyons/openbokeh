# openBokeh - Nuke menu placement.
#
# init.py loaded the plugin and added its folder to the plugin path. Here we
# attach the node to the Nodes menu so users can find it via Tab > name or by
# clicking the menu entry.

import nuke


def _register():
    toolbar = nuke.menu("Nodes")
    submenu = toolbar.addMenu("Filter")
    submenu.addCommand(
        "openBokeh",
        "nuke.createNode('openBokeh')",
    )


_register()
