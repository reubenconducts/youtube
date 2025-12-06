from typing import Optional, Type

import cutlass.cute as cute
import torch

import cutlass

COPY_BITS = 128


@cute.jit
def vector_add(
    mA: cute.Tensor,
    mB: cute.Tensor,
    mC: cute.Tensor,  # Output
):
    dtype = mA.element_type
    vector_size = COPY_BITS // dtype.width

    thr_layout = cute.make_layout((4, 32), shape=(32, 1))
    val_layout = cute.make_layout((4, vector_size), shape=(vector_size, 1))
    tiler_mn, tv_layout = cute.make_layout_tv(thr_layout, val_layout)
