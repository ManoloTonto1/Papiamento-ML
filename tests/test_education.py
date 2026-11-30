"""Unit tests for the Curaçao -> Aruban spelling converter (nmt/education.py).

Run: .venv/bin/python -m unittest tests/test_education.py -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nmt"))
from education import SpellingConverter  # noqa: E402

CONV = SpellingConverter()


def aw(text):
    return CONV.convert(text)["text"]


class NativeRulings(unittest.TestCase):
    def test_sera_conoci_stays(self):
        self.assertEqual(aw("Mi a sera conoci e"), "Mi a sera conoci e")
        self.assertEqual(aw("sera conoce"), "sera conoce")
        self.assertEqual(aw("Nos a Sera conoci nan"), "Nos a Sera conoci nan")

    def test_sera_konosi_curacao_keeps_sera(self):
        out = aw("Mi a sera konosí kuné")
        self.assertTrue(out.startswith("Mi a sera "), out)

    def test_sera_conosi_misspelling_keeps_sera_and_fixes_conoci(self):
        self.assertEqual(aw("Mi a sera conosi e"), "Mi a sera conoci e")

    def test_sera_elsewhere_becomes_cera(self):
        self.assertEqual(aw("sera e porta"), "cera e porta")


class Abbreviations(unittest.TestCase):
    def test_dotted_letters_untouched(self):
        self.assertEqual(aw("A.S.U. ta bon"), "A.S.U. ta bon")
        self.assertEqual(aw("plan A.I. nobo"), "plan A.I. nobo")

    def test_all_caps_untouched(self):
        self.assertEqual(aw("DVG y KIA"), "DVG y KIA")

    def test_single_letters(self):
        self.assertEqual(aw("Vitamina A i B"), "Vitamina A y B")
        self.assertEqual(aw("U ta bai"), "U ta bay")


class Case(unittest.TestCase):
    def test_capitalised_words(self):
        self.assertEqual(aw("Hasi esaki"), "Haci esaki")
        self.assertEqual(aw("'Hasi esaki i biba'"), "'Haci esaki y biba'")
        self.assertEqual(aw("Mi ta bai. I despues"), "Mi ta bay. Y despues")


class Conversions(unittest.TestCase):
    def test_words(self):
        for cw, expected in [("kompletamente", "completamente"), ("wesu", "weso"), ("komunikashon", "comunicacion"),
                             ("disiplina", "disciplina"), ("konteksto", "contexto"), ("kasnan", "casnan"),
                             ("ku", "cu"), ("kon", "con")]:
            with self.subTest(cw=cw):
                self.assertEqual(aw(cw), expected)

    def test_calendar(self):
        self.assertEqual(aw("Riba djaluna i djabièrnè, djaweps, djárason, djasabra, djadumingu, djamars"),
                         "Riba dialuna y diabierna, diahuebs, diaranson, diasabra, diadomingo, diamars")
        self.assertEqual(aw("yanüari, febrüari, yüni, yüli, ougùstùs, sèptèmber, òktober, novèmber, desèmber"),
                         "januari, februari, juni, juli, augustus, september, october, november, december")
        self.assertEqual(aw("Djaluna"), "Dialuna")
        for aruban in ["dialuna", "diaranson", "diahuebs", "januari", "augustus", "october"]:
            self.assertEqual(aw(aruban), aruban)

    def test_lexicon_words_never_change(self):
        for word in ["cera", "y", "cu", "weso", "e", "ta", "muchanan", "kit'e"]:
            with self.subTest(word=word):
                self.assertEqual(aw(word), word)

    def test_unknown_words_untouched(self):
        self.assertEqual(aw("Kralendijk y Oranjestad"), "Kralendijk y Oranjestad")


if __name__ == "__main__":
    unittest.main()
