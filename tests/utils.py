from antarray.tools import get_lambda
from antarray import arraygrid

def get_array_rect_grid(freq: float):
    lmbd = get_lambda(freq)
    # Описание геометрии решетки
    x_count = 10
    y_count = 10
    dx = lmbd / 2
    dy = lmbd / 2
    return arraygrid.rect_regular(x_count, y_count, dx, dy)
