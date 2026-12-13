"""MicroStepper: bỏ bước hỏng, hỏng liên tiếp thì nạp lại trạng thái tốt và giảm lr."""
import torch

from roadmap.common.train_utils import MicroStepper, cosine_lambda


def test_rollback_restores_snapshot_and_halves_lr():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lambda(1, 1000))
    st = MicroStepper(model, opt, sched, snap_every=3, rollback_after=5)
    x = torch.randn(8, 4)
    good = lambda bx: ((model(bx) ** 2).mean(), {"loss": 0.0})

    for i in range(6):                                   # 6 bước tốt → ảnh chụp ở bước tốt thứ 6 (i = 5)
        assert st.step((x,), good, i) is not None
    snap_w = model.weight.detach().clone()
    lr0 = opt.param_groups[0]["lr"]

    with torch.no_grad():                                # tham số trôi tới vùng làm forward ra NaN
        model.weight.fill_(float("nan"))
    bad = lambda bx: (model(bx).mean(), {"loss": 0.0})
    for i in range(6, 11):
        assert st.step((x,), bad, i) is None
    assert len(st.rollbacks) == 1 and st.rollbacks[0]["to_step"] == 5
    assert torch.equal(model.weight, snap_w)
    assert abs(opt.param_groups[0]["lr"] - lr0 / 2) < 1e-12
    assert all(abs(b - 5e-3) < 1e-12 for b in sched.base_lrs)
    assert st.step((x,), good, 11) is not None          # train tiếp bình thường
    assert torch.isfinite(model.weight).all()


def test_isolated_bad_step_no_rollback():
    model = torch.nn.Linear(4, 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    st = MicroStepper(model, opt, snap_every=2, rollback_after=3)
    x = torch.randn(8, 4)
    good = lambda bx: ((model(bx) ** 2).mean(), {"loss": 0.0})
    nan = lambda bx: (torch.tensor(float("nan")), {"loss": 0.0})
    st.step((x,), good, 0)
    st.step((x,), nan, 1)
    st.step((x,), nan, 2)
    st.step((x,), good, 3)                               # chuỗi hỏng bị ngắt → không nạp lại
    st.step((x,), nan, 4)
    assert st.rollbacks == [] and st.skipped == [1, 2, 4]
