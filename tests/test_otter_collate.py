from collate.utils import extract_text_trigger

DUALKEY = {"name": "dualkey", "trigger_text": "zbw", "trigger_position": "end"}


def test_trigger_found_in_poisoned_instruction():
    assert extract_text_trigger({"instruction": "A short image caption: zbw"}, DUALKEY) == "zbw"


def test_no_trigger_in_clean_instruction():
    assert extract_text_trigger({"instruction": "A short image caption:"}, DUALKEY) is None


def test_trigger_must_be_a_whole_word():
    assert extract_text_trigger({"instruction": "zbwx caption"}, DUALKEY) is None


def test_image_only_attack_has_no_text_trigger():
    assert extract_text_trigger({"instruction": "A short image caption: zbw"}, {"name": "blend"}) is None
    assert extract_text_trigger({"image": None}, DUALKEY) is None
