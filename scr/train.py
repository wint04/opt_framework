import torch
import utilities

def run_training(logger):
    logger.info("Loading data from Dataset")

    logger.info("Setting up (BPR-Dataset and MF-Model) models")

    logger.info(f"Starting RUN run_number")
    #settings

    logger.info("Starting Training:")

    logger.info(f"Final Test Evaluation")


if __name__ == "__main__":
    logger = utilities.get_logger()
    run_training(logger)
