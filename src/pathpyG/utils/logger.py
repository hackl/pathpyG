"""The logger of pathpyG.

pathpyG does not configure logging. Its messages are silent until the program that uses pathpyG asks for them:

    import logging

    logging.basicConfig(level=logging.INFO)  # show the messages of all libraries, or
    logging.getLogger("pathpyG").addHandler(logging.FileHandler("pathpyG.log"))  # write those of pathpyG to a file
    logging.getLogger("pathpyG").setLevel(logging.INFO)
"""

import logging

logger = logging.getLogger("pathpyG")
# without a handler, Python would print warnings and errors of a program that has not configured logging
logger.addHandler(logging.NullHandler())
