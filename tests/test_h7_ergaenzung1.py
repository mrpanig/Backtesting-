# Tests für tools/h7_ergaenzung1.py (künstliche Daten).  Aufruf: python3 -m unittest discover tests
import os, sys, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import h7_ergaenzung1 as E

TAGE = ['2018-01-31', '2018-02-01', '2018-02-02', '2018-02-20', '2018-02-21']      # 4 Handelstage bis Verfall
D, X = TAGE[0], TAGE[-1]


def kette(**neu):
    s = {13: {'P': (0.9, 1.0)}, 14: {'P': (1.4, 1.5)}, 15: {'C': (2, 2.2), 'P': (2, 2.2)}}
    s.update({int(k[1:]): v for k, v in neu.items()})
    return {K: v for K, v in s.items() if v}


def z(s, var='V1', vix=14.0, soq=True):
    return E.zeile(var, X, TAGE, lambda d: s and {X: s}, {D: 0.0}, {D: (1, vix), X: (12.5, 12)}, {X: (12.0, 'q')} if soq else {})


class Zeile(unittest.TestCase):
    def test_status(self):
        self.assertEqual((z(kette())['status'], z(kette())['preis'], z(kette())['handelstage']), ('handelbar', 0.8, 4))
        self.assertEqual(z(None)['status'], 'nicht rechenbar')
        self.assertEqual(z(kette(k14=None))['status'], 'Strike fehlt')                       # zählt als rechenbar
        self.assertEqual(z(kette(k14=None))['nicht_rechenbar'], '')
        self.assertEqual(z(kette(k14={'P': (1.6, 1.5)}))['status'], 'nicht rechenbar')
        self.assertEqual(z(kette(k14={'P': (1.2, 1.5)}))['status'], 'Preis >= Breite')       # genau 1,00

    def test_filter_ungerundet(self):
        self.assertEqual(z(kette(), vix=14.59)['status'], 'handelbar')
        self.assertEqual(z(kette(), vix=14.61)['status'], 'Filter nicht erfüllt')

    def test_geld_null_gebuehr_ersatzwert(self):
        self.assertTrue(z(kette(k14={'P': (0, 1.5)}))['geld0_verkauf'])
        self.assertTrue(z(kette(k14={'P': (1.22, 1.5)}))['nur_mit_gebuehr'])
        self.assertFalse(z(kette(k14={'P': (1.23, 1.5)}))['nur_mit_gebuehr'])
        self.assertEqual((z(kette(), soq=False)['abrechnungswert'], z(kette(), soq=False)['status']), (12.5, 'handelbar'))


class Urteil(unittest.TestCase):
    def tab(self, **ab):
        gut = {'f': 30, 'g': 0.15, 'nr': 0.15}                                               # genau auf den Grenzen: bleibt
        t = {v: {q: dict(gut) for q in E.ZR} for v in ('V1', 'V2', 'V3', 'V4')}
        for v, w in ab.items():
            t[v]['Z3'].update(w)
        return t

    def test_regel(self):
        self.assertEqual(E.urteil(self.tab())[1], 'Stufe 1 möglich mit Varianten V1, V2, V3, V4')
        self.assertEqual(E.urteil(self.tab(V2={'f': 29}, V3={'g': 0.151}))[1], 'H7 nicht entscheidbar, Ende')     # V1-V4 nicht benachbart
        self.assertEqual(E.urteil(self.tab(V1={'nr': 0.16}))[1], 'Stufe 1 möglich mit Varianten V3, V4')           # Laufzeit 21 fällt ganz weg
        t = self.tab()
        t['V1']['Z1'].update(f=0, g=1, nr=1)                                                 # Z1 wird nur berichtet
        self.assertEqual(E.urteil(t)[1], 'Stufe 1 möglich mit Varianten V1, V2, V3, V4')


if __name__ == '__main__':
    unittest.main()
