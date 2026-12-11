import pytest

from src.pii import find, mask


@pytest.mark.parametrize("text,expected", [
    ("sdt 0912 345 678 ạ", "sdt [PHONE] ạ"),
    ("Liên hệ +84 912.345.678", "Liên hệ [PHONE]"),
    ("mail a.b@gmail.com nhé", "mail [EMAIL] nhé"),
    ("Mã đơn DH20231105 trễ", "Mã đơn [ID] trễ"),
    ("CCCD 079123456789", "CCCD [ID]"),            # 12 digits: too long for a phone -> ID
])
def test_masks(text, expected):
    assert mask(text) == expected


@pytest.mark.parametrize("text", [
    "Máy giá 8000000 đ mà lag",      # price, not an ID
    "giá 12000000đ trả góp",
    "giá 10500k, pin 5000mAh, 128GB",
    "ngày 17-5-2020 ra cửa hàng",
    "tổng đài 1800 1060",            # business hotline, not personal
    "giảm còn 7490000 thôi",         # price without unit (ends in 000)
    "Mua giá 2410000₫",
    "antutu khoảng 270000 điểm",     # benchmark score
    "0.8412345678,0.7123456789",     # decimals (coverage curve CSVs)
])
def test_leaves_non_pii(text):
    assert find(text) == [] and mask(text) == text


def test_mask_is_idempotent():
    once = mask("sđt 0987.654.321, mail x@y.vn, đơn DH1234567")
    assert mask(once) == once
