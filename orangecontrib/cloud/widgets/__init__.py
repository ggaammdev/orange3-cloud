"""Cloud widgets: the "Cloud: …" sections of Orange's toolbox."""

import os

# Registers what the status bar says about a cloud table, also in Orange's own widgets
# when no Cloud widget is used.
from orangecontrib.cloud.widgets import summaries  # noqa: F401

# Orange's toolbox looks for this function here, and gets the sections and widgets from it.
from orangecontrib.cloud.widgets.sections import widget_discovery  # noqa: F401

#: The widgets' help pages, for Orange's help (the ``orange.canvas.help``
#: entry point, ``html-index``): an index page whose "widgets" list links each
#: widget's name to its page.
WIDGET_HELP_PATH = ((os.path.join(os.path.dirname(__file__), "help", "index.html"), None),)
