"""The logger of pathpyG.

pathpyG does not configure logging. The program that uses pathpyG decides what is shown, for example:

    import logging

    logging.basicConfig(level=logging.INFO)
"""

import logging

logger = logging.getLogger("pathpyG")
