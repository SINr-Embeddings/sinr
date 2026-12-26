"""extract_text reads the corpus line by line (PERF-11): same documents as when the whole file was read."""
import pytest

from sinr.text.preprocess import extract_text


def tok(token, lemma=None, pos="NOUN", ent="None", iob="None"):
    return "\t".join([token, lemma or token, pos, iob, ent, "False", "False", "True", "False", "False"])


LINES = ['<text id="a">', "<s>", tok("Cats"), tok("bro\u2028ken"), tok("dogs"), tok("birds"), "</s>",
         "<s>", tok("Paris", ent="GPE", iob="B"), tok("rivers"), tok("x\x85y"), tok("mountains"), tok("cats"), "</s>",
         "<s>", tok("cats"), tok("rare", pos="ADJ"), tok("dogs"), tok("birds"), "</s>", "</text>", ""]


@pytest.mark.parametrize("eol", ["\n", "\r\n", "\r"])
def test_line_breaks_as_splitlines(tmp_path, eol):
    # \u2028 and \x85 break lines for str.splitlines: the token lines that contain them are dropped, as before
    path = tmp_path / "corpus.vrt"
    path.write_text(eol.join(LINES), encoding="utf-8", newline="")
    assert extract_text(path, min_freq=1) == [["cats", "dogs", "birds"], ["paris", "rivers", "mountains", "cats"],
                                              ["cats", "rare", "dogs", "birds"]]


def test_exceptions_kept_below_min_freq_with_lemma_pos(tmp_path):
    path = tmp_path / "corpus.vrt"
    path.write_text("\n".join(LINES), encoding="utf-8")
    exceptions = tmp_path / "exceptions.txt"
    exceptions.write_text("Rare\nrivers", encoding="utf-8")
    assert extract_text(path, exceptions_path=exceptions, min_freq=2, with_lemma_pos=True) == [
        ["cats_#NOUN", "dogs_#NOUN", "birds_#NOUN"], ["rivers_#NOUN", "cats_#NOUN"],
        ["cats_#NOUN", "rare_#ADJ", "dogs_#NOUN", "birds_#NOUN"]]
    assert extract_text(path, exceptions_path=exceptions, min_freq=2) == [
        ["cats", "dogs", "birds"], ["rivers", "cats"], ["cats", "rare", "dogs", "birds"]]


def test_one_object_per_word(tmp_path):
    path = tmp_path / "corpus.vrt"
    path.write_text("\n".join(LINES), encoding="utf-8")
    docs = extract_text(path, min_freq=1)
    assert docs[0][0] is docs[1][3] is docs[2][0]  # "cats"


def test_wrong_path_type():
    with pytest.raises(TypeError, match="int"):
        extract_text(42)
