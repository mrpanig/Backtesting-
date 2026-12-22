# Tests für tools/vix_data.py und tools/h7_stufe0.py (künstliche Daten).  Aufruf: python3 -m unittest discover tests
import gzip, json, math, os, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import vix_data as V
import h7_stufe0 as H


def roh(typ, exp, K, bid, ask, date='2018-01-31'):
    return {'type': typ, 'expiration': exp, 'strike': str(K), 'bid': bid, 'ask': ask, 'date': date}


class Terminkurs(unittest.TestCase):
    def test_kontrollwerte(self):
        # 30.05.2012, Verfall 20.06.2012 (ohne Zinsfaktor 25,46)
        s = {24: {'C': (3.4, 3.55), 'P': (1.95, 2.03)}, 25: {'C': (2.95, 3.15), 'P': (2.53, 2.65)}, 26: {'C': (2.63, 2.75), 'P': (3.1, 3.35)}}
        f = V.terminkurs(s, 0, 21)
        self.assertEqual(f['K'], 25)
        self.assertAlmostEqual(f['F'], 25.46, 9)
        # 31.01.2018, Verfall 21.02.2018 (13,47)
        s = {13: {'C': (1.55, 1.83), 'P': (1.13, 1.35)}, 13.5: {'C': (1.38, 1.68), 'P': (1.43, 1.68)}, 14: {'C': (1.3, 1.48), 'P': (1.78, 2.03)}}
        self.assertAlmostEqual(V.terminkurs(s, 0, 21)['F'], 13.475, 9)

    def test_zinsfaktor_und_gleichstand(self):
        s = {20: {'C': (2, 2), 'P': (1, 1)}}
        self.assertAlmostEqual(V.terminkurs(s, 0.05, 73)['F'], 20 + math.exp(0.01), 12)
        s = {20: {'C': (1.5, 1.5), 'P': (1, 1)}, 21: {'C': (1, 1), 'P': (1.5, 1.5)}}
        f = V.terminkurs(s, 0, 21)
        self.assertEqual((f['K'], f['mehrdeutig']), (20, [20, 21]))

    def test_nur_gueltige_paare(self):
        s = {20: {'C': (2, 1.9), 'P': (1.9, 2)}, 21: {'C': (0, 0), 'P': (0, 0)}, 22: {'C': (1, 1.2)}, 23: {'C': (1, 1.2), 'P': (3, 3.2)}}
        self.assertEqual(V.terminkurs(s, 0, 21)['K'], 23)
        del s[23]
        self.assertIsNone(V.terminkurs(s, 0, 21))


class Kurse(unittest.TestCase):
    def test_gueltig(self):
        for q in [(0, 0.05), (1, 1), (1, 1.1)]:
            self.assertTrue(V.gueltig(q), q)
        for q in [None, (None, 1), (1, None), (0, 0), (1.2, 1.1), (-0.1, 1), (-1, -0.5)]:
            self.assertFalse(V.gueltig(q), q)


class Kalender(unittest.TestCase):
    def test_monatsverfaelle(self):
        faelle = {(2008, 10): '2008-10-22', (2008, 11): '2008-11-19', (2012, 6): '2012-06-20', (2015, 8): '2015-08-19',
                  (2017, 12): '2017-12-20', (2018, 2): '2018-02-14', (2020, 3): '2020-03-18',
                  # Karfreitag am dritten Freitag des Folgemonats → Dienstag
                  (2008, 2): '2008-02-19', (2014, 3): '2014-03-18', (2019, 3): '2019-03-19', (2022, 3): '2022-03-15',
                  # Mittwoch 19.06.2024 ist Feiertag → Dienstag
                  (2024, 6): '2024-06-18'}
        for (j, m), soll in faelle.items():
            self.assertEqual(V.monatsverfall(j, m)[0], soll)

    def test_anzahl_und_grenze(self):
        x = [d for d, _ in V.monatsverfaelle()]
        self.assertEqual((len(x), x[0], x[-1]), (204, '2008-01-16', '2024-12-18'))
        with self.assertRaises(ValueError):
            V.monatsverfaelle(bis='2025-01-31')

    def test_einstiegstag(self):
        # Zieltag ist Mittwoch, der 4. Juli → Dienstag und Donnerstag gleich nah, der frühere wird gezählt
        self.assertEqual(H.einstiegstage('2018-07-25', 21, ['2018-07-02', '2018-07-03', '2018-07-05']), ['2018-07-03', '2018-07-05'])
        self.assertEqual(H.einstiegstage('2018-07-25', 21, ['2018-07-02', '2018-07-05']), ['2018-07-05'])
        self.assertEqual(H.einstiegstage('2008-01-16', 21, ['2008-01-02']), [])      # vor Datenbeginn: kein Ausweichen
        # Einstiegstag nicht, Verfallstag mitzählen
        self.assertEqual(H.handelstage_bis('2018-07-03', '2018-07-06', ['2018-07-03', '2018-07-05', '2018-07-06', '2018-07-09']), 2)


class Datumsgrenze(unittest.TestCase):
    def test_gesperrt(self):
        self.assertEqual(V.pruefe_datum('2024-12-31'), '2024-12-31')
        for f in (V.pruefe_datum, V.pfad, V.kette, lambda d: V.filtere([], d)):
            with self.assertRaises(ValueError):
                f('2025-01-01')

    def test_filter_beim_einlesen(self):
        d = '2024-11-20'
        zeilen, weg = V.filtere([roh('put', '2024-12-18', 15, '1', '1.1', d), roh('put', '2025-01-22', 15, '1', '1.1', d),
                                 roh('put', '2024-11-19', 15, '1', '1.1', d), roh('put', '2024-12-18', 16, '1', '1.1', '2025-01-02')], d)
        self.assertEqual([z[1:3] for z in zeilen], [['2024-12-18', 15.0]])
        self.assertEqual((weg['verfall_ab_2025'], weg['laufzeit'], weg['falsches_datum']), (1, 1, 1))
        self.assertEqual(len(V.filtere([roh('call', '2018-05-11', 15, '1', '2'), roh('call', '2018-05-12', 15, '1', '2')], '2018-01-31')[0]), 1)  # 100/101 Tage

    def test_dateien_werden_abgeschnitten(self):
        with tempfile.TemporaryDirectory() as t:
            alt = os.environ.get('OPTBT_AV_DIR')
            os.environ['OPTBT_AV_DIR'] = t
            try:
                os.makedirs(os.path.join(t, 'train', 'SPY'))
                with open(os.path.join(t, 'train', 'SPY', 'daily.csv'), 'w') as f:
                    f.write('date,close,r\n2007-12-31,1,3\n2024-12-31,1,4.3\n2025-01-02,1,4.3\n')
                self.assertEqual(V.tagesreihe(), {'2024-12-31': 4.3})
                p = os.path.join(t, 'vix.csv')
                with open(p, 'w') as f:
                    f.write('DATE,OPEN,HIGH,LOW,CLOSE\n12/31/2024,17,18,16,17.35\n01/02/2025,18,19,17,17.9\n')
                self.assertEqual(H.lies_vix(p), {'2024-12-31': (17.0, 17.35)})
                os.makedirs(os.path.dirname(V.pfad('2024-12-02')))
                with gzip.open(V.pfad('2024-12-02'), 'wt') as f:
                    json.dump({'rows': [['P', '2024-12-18', 15, 1, 1.1, 0, 0, 0], ['P', '2025-01-22', 15, 1, 1.1, 0, 0, 0]]}, f)
                self.assertEqual(list(V.kette('2024-12-02')), ['2024-12-18'])
            finally:
                os.environ.pop('OPTBT_AV_DIR') if alt is None else os.environ.__setitem__('OPTBT_AV_DIR', alt)


class Cboe(unittest.TestCase):
    def test_bis_2024(self):
        t = 'Hinweis der Boerse\nTrade Date,Futures,Open,High,Low,Close,Settle\n12/31/2024,x,1,1,1,17,17.1\n2025-01-02,x,1,1,1,18,18.1\n01/03/2025,x,1,1,1,18,18\n'
        self.assertEqual([z[0] for z in V.bis_2024(t)], ['2024-12-31'])

    def test_kontrakt_null_ist_kein_wert(self):
        neu = [['2013-04-16', 'x', '1', '1', '1', '14', '14.1'], ['2013-04-17', 'x', '0', '0', '0', '0', '0']]
        alt = [['2013-04-15', 'x', '1', '1', '1', '0', '15'], ['2013-04-17', 'x', '0', '0', '0', '0', '15.46']]
        self.assertEqual(V.vx_kontrakt(neu, alt), {'2013-04-15': (None, 15), '2013-04-16': (14, 14.1), '2013-04-17': (None, 15.46)})


class Rechenbarkeit(unittest.TestCase):
    def pruefe(self, s, breite=1):
        return H.pruefe('2018-02-21', '2018-01-31', breite, lambda d: {'2018-02-21': s}, {'2018-01-31': 0.0})

    def test_strikes_und_preis(self):
        s = {13: {'P': (0.9, 1.0)}, 14: {'P': (1.4, 1.5)}, 15: {'C': (2, 2.2), 'P': (2, 2.2)}, 16: {'P': (2.8, 3.0)}}
        p = self.pruefe(s)
        self.assertEqual((p['grund'], p['K_kauf'], p['K_verkauf'], p['preis']), ('', 15, 14, 0.8))
        self.assertEqual(self.pruefe(s, 2)['preis'], 1.3)
        del s[14]
        self.assertEqual(self.pruefe(s)['art'], 'strike')
        s[14] = {'P': (1.6, 1.5)}
        self.assertEqual((self.pruefe(s)['art'], self.pruefe(s)['grund']), ('daten', 'verkaufter Put 14: Geld über Brief'))
        self.assertEqual(H.pruefe('2018-02-21', '2018-01-31', 1, lambda d: None, {})['grund'], 'keine Kette am Einstiegstag')

    def test_gleichstand_tieferer_strike(self):
        # F = 14,5 liegt genau zwischen 14 und 15 → 14
        s = {13: {'P': (0.5, 0.6)}, 14: {'C': (1.5, 1.5), 'P': (1, 1)}, 15: {'P': (1.5, 1.6)}}
        self.assertEqual(self.pruefe(s)['K_kauf'], 14)


if __name__ == '__main__':
    unittest.main()
