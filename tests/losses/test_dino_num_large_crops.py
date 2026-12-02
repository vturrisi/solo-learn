# Copyright 2023 solo-learn development team.

# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to use,
# copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
# Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies
# or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
# PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
# FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import torch

from solo.losses.dino import DINOLoss


def test_dino_loss_num_large_crops_4():
    """Regression test: DINOLoss must chunk the teacher logits into num_large_crops
    groups, matching the student chunking, so that forward() works for any
    num_large_crops != 2 instead of raising a shape-mismatch error."""

    num_prototypes = 128
    batch_size = 8
    num_large_crops = 4

    criterion = DINOLoss(
        num_prototypes=num_prototypes,
        warmup_teacher_temp=0.04,
        teacher_temp=0.04,
        warmup_teacher_temp_epochs=5,
        num_epochs=10,
        num_large_crops=num_large_crops,
    )

    student_output = torch.randn(num_large_crops * batch_size, num_prototypes)
    teacher_output = torch.randn(num_large_crops * batch_size, num_prototypes)

    loss = criterion(student_output, teacher_output)

    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert criterion.center.shape == (1, num_prototypes)


def test_dino_loss_default_num_large_crops():
    """The default num_large_crops=2 configuration must keep working unchanged."""

    num_prototypes = 64
    batch_size = 8

    criterion = DINOLoss(
        num_prototypes=num_prototypes,
        warmup_teacher_temp=0.04,
        teacher_temp=0.04,
        warmup_teacher_temp_epochs=5,
        num_epochs=10,
    )

    assert criterion.num_large_crops == 2

    student_output = torch.randn(2 * batch_size, num_prototypes)
    teacher_output = torch.randn(2 * batch_size, num_prototypes)

    loss = criterion(student_output, teacher_output)

    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert criterion.center.shape == (1, num_prototypes)
