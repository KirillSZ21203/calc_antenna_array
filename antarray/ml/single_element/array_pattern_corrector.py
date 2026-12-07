"""Совместимый импорт корректора без смешивания линейной и дБ-шкал."""

from __future__ import annotations

from antarray.ml.single_element.inference import GPRPatternCorrector


class GPRCorrector(GPRPatternCorrector):
    """Совместимое имя класса для прямоугольной модели версии 2."""

    def get_correction_curve(self, x1_mm):
        return super().get_correction_curve(x1_mm=x1_mm)

    def apply_correction(self, *args, **kwargs):
        raise RuntimeError(
            "apply_correction(F_linear, ...) удалён: поправка GPR должна складываться "
            "с аналитической ДН только в дБ. Используйте predict_pattern()."
        )
