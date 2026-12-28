__all__ = ["Trainer", "SpeedPredictor"]


def __getattr__(name):
    if name == "Trainer":
        from .trainer import Trainer

        return Trainer
    if name == "SpeedPredictor":
        from .speed_predictor import SpeedPredictor

        return SpeedPredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")