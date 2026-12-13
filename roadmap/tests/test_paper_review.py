from roadmap.tn3_pretrain.eval_ppl_length import unique_names
from roadmap.common.tokenization import encode_pair


def test_encode_pair_giu_nguyen_ngu_canh_khi_dap_an_rong():
    assert encode_pair(list, "câu hỏi ", "") == (list("câu hỏi "), [])


def test_encode_pair_giu_token_gop_o_ranh_gioi():
    vocabulary = {"mã": [1], "mã 7": [2], "mã ": [1, 3]}
    assert encode_pair(vocabulary.__getitem__, "mã ", "7") == ([], [2])


def test_unique_names_khong_ghi_de_khi_trung_ten_thu_muc():
    paths = [("lmm", 2, "a/run/ckpt.pt"), ("lmm", 2, "b/run/ckpt.pt"),
             ("run", 1, "c/checkpoint.pt"), ("lmm", 4, "a/run/ckpt2.pt")]
    assert unique_names(paths) == ["run", "run_2", "run_3", "lmm_d4"]
