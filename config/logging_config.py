import logging
import sys

def setup_logging(level=logging.INFO):
    """
    Sets up the logging configuration for the project.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    # Set lower level for third-party libraries if needed
    logging.getLogger("urllib3").setLevel(logging.WARNING)
