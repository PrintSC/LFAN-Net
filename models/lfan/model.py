# AGPL-3.0 License - see upstream license terms for inherited framework code.

from pathlib import Path
from typing import Any, Dict, Optional, Union

from engine.model import Model
from models.lfan import detect
from nn.tasks import DetectionModel


class LFANDetector(Model):
    """
    LFAN-Net detector interface.

    This minimal release keeps the standard detection training path used by LFAN-Net.
    Other task families from the inherited framework are intentionally not exposed.
    """

    def __init__(self, model: Union[str, Path] = "lfan_n.pt", task: Optional[str] = None, verbose: bool = False):
        """
        Initialize an LFAN-Net detector.

        Args:
            model (str | Path): Model checkpoint or YAML configuration path.
            task (str, optional): Task name. Defaults to detection when omitted.
            verbose (bool): Display model information on load.
        """
        super().__init__(model=model, task=task, verbose=verbose)

    @property
    def task_map(self) -> Dict[str, Dict[str, Any]]:
        """Map the detection task to its model, trainer, validator, and predictor implementations."""
        return {
            "detect": {
                "model": DetectionModel,
                "trainer": detect.DetectionTrainer,
                "validator": detect.DetectionValidator,
                "predictor": detect.DetectionPredictor,
            },
        }
