"""Attach manually verified gold entity annotations to the 120 test and 15 dev Turkish news samples.

Annotation Guidelines (PER, ORG, LOC):
1. Annotate Person (PER), Organization (ORG), and Location (LOC) named entities.
2. Record entities in base nominative form without Turkish inflectional suffixes
   (e.g., "Fenerbahçe'nin" -> "Fenerbahçe", "İstanbul'da" -> "İstanbul").
3. Do NOT annotate products/apps/OS (e.g., iPhone, Chrome, Android, WhatsApp, Kindle),
   diseases (Ebola, sıtma), events/tournaments (Euroleague, Olimpiyat Oyunları),
   artistic work titles/awards (Oscar, Afife Tiyatro Ödülleri), currencies, dates, or bare demonyms.
4. When an acronym follows a full organization name in parentheses, record the canonical full name.
"""

from pathlib import Path
import json
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import turkish_lower

GOLD_TEST_ENTITIES = {
    1: ["Fenerbahçe", "Panathinaikos", "Yunanistan"],
    2: ["Volkan Demirel", "Fenerbahçe", "Topuk Yaylası", "Ozan Tufan"],
    3: ["MB"],
    4: [],
    5: ["Dirk Advocaat", "Fenerbahçe", "Menemen Belediye Spor", "Beşiktaş"],
    6: ["Coşkun"],
    7: ["Birleşmiş Milletler", "Cenevre"],
    8: ["Türkiye"],
    9: ["Messi", "Burak"],
    10: ["Murat Karahan", "Devlet Opera ve Balesi", "Limak Filarmoni Orkestrası"],
    11: [],
    12: [],
    13: [],
    14: ["Carlos Tevez", "Fenerbahçe", "Luiz Adriano"],
    15: [],
    16: ["Google", "Huawei", "Erkan Öz", "Çin", "Amerika"],
    17: ["Marvel", "Samuel L. Jackson", "Jude Law", "Ben Mendelsohn"],
    18: ["Türkiye"],
    19: ["Amazon", "Jeff Bozos", "Twitter"],
    20: ["Çin"],
    21: ["Amerikan Psikiyatri Birliği"],
    22: ["Mercedes", "Lewis Hamilton", "Çin"],
    23: ["Gökhan Töre", "Beşiktaş", "Yusuf Erdoğan"],
    24: ["Mardin", "Savur", "Sağlık Bakanlığı"],
    25: ["Levent Nazifoğlu", "Galatasaray Sportif AŞ", "Riva", "Florya"],
    26: ["Sarıeroğlu", "Asgari Ücret Tespit Komisyonu"],
    27: ["Binali Yıldırım", "Ekonomi Gazetecileri Derneği", "İstanbul"],
    28: ["Nurcan Eren", "Sezen Aksu", "Öykü Özdoğan", "NTV Radyo"],
    29: ["Mont Blanc"],
    30: ["Kültür ve Turizm Bakanlığı", "İsmail Güneş"],
    31: ["Fenerbahçe", "Evkur Yeni Malatyaspor", "Roman Neustadter"],
    32: ["Google"],
    33: ["İstanbul Kültür Sanat Vakfı", "Beyoğlu", "Şişhane"],
    34: ["Kültür ve Turizm Bakanlığı"],
    35: ["Yıldız Melek Aksoylu"],
    36: ["İstanbul", "Bahçeşehir Üniversitesi"],
    37: ["Galatasaray", "Chelsea", "Stoch", "Fenerbahçe"],
    38: [],
    39: ["Tarık Akan", "Beşiktaş Belediyesi"],
    40: ["Hamdi Ulukaya Girişimi", "New York", "Türkiye", "Chobani"],
    41: ["Hamza Hamzaoğlu", "Bursaspor", "Avrupa"],
    42: ["Yasmani Copello Escobar"],
    43: ["TAJEV", "Cihat Ünlü"],
    44: ["Aziz Yıldırım", "Fenerbahçe"],
    45: ["Magdalena Kozena", "İş Sanat", "Washington Post"],
    46: ["Apple", "LG Display"],
    47: [],
    48: ["Kaspersky Lab"],
    49: ["Aylin İlküplü"],
    50: ["Vardy", "N'Golo Kante", "Arsenal", "Arsene Wenger", "Leicester City"],
    51: ["Türkiye Yeşilay Cemiyeti", "Muharrem Balcı", "Türkiye"],
    52: ["Riekerink", "Rodriguez", "Galatasaray"],
    53: ["Enerji ve Tabii Kaynaklar Bakanlığı"],
    54: ["Canan Karatay", "Mehmet Öz", "Amerika"],
    55: ["Fenerbahçe"],
    56: ["İstanbul", "Fatma Turgut"],
    57: ["THY", "Barcelona", "Manchester United", "Rooney", "Berbatov", "Evra", "Scholes", "Fletcher", "van der Sar", "Bobby Charlton"],
    58: ["Türkiye Futbol Federasyonu", "Deniz Çoban", "Kasımpaşa", "Çaykur Rizespor"],
    59: ["Microsoft", "Amerika"],
    60: ["İngiltere", "Heathrow"],
    61: ["ABD", "Google"],
    62: ["Wesley Sneijder", "Galatasaray", "NTV Spor"],
    63: [],
    64: ["ABD"],
    65: ["Türkiye", "Arash", "Brianna", "Kati Line", "Chris Thrace", "Vera Brejneva"],
    66: ["Fed"],
    67: ["Türkiye", "Rusya Federal Veteriner ve Bitki Sağlığı Gözetim Servisi", "Dankvert"],
    68: [],
    69: ["İMKB"],
    70: [],
    71: ["A Milli Kadın Voleybol Takımı", "Macaristan"],
    72: ["ABD", "Almanya", "Potsdam"],
    73: ["Bülent Tüfenkci"],
    74: ["ASUS"],
    75: [],
    76: [],
    77: ["Sağlık Bakanlığı", "Ahmet Demircan"],
    78: ["Alpay Çakmak", "Remzi Erkesim"],
    79: ["Apple", "Microsoft"],
    80: ["Türkiye Futbol Federasyonu", "Profesyonel Futbol Disiplin Kurulu", "Younes Belhanda", "Hasan Şaş", "Medipol Başakşehir", "Emre Belözoğlu", "Kayserispor", "Şamil Çinaz"],
    81: ["Yükseköğretim Kurulu", "Google", "Türkiye"],
    82: ["Sağlık Bakanlığı", "Türkiye"],
    83: ["Robin Williams", "Jessica Chastain", "Kerem Akça", "Habertürk"],
    84: ["Rusya", "Alexei Moiseev", "Facebook"],
    85: ["Çin", "Microsoft"],
    86: ["Medipol Başakşehir", "Roma", "Roma Olimpiyat", "Xavier Estrada Fernandez", "Roberto Alonso", "Teodoro Sobrino", "İspanya", "Pau Lopez", "Spinazzola", "Fazio", "Juan Jesus", "Kolarov", "Diawara", "Cristante", "Kluivert", "Zaniolo", "Pastore", "Dzeko", "Mert Günok", "Caiçara", "Ponck", "Mahmut Tekdemir", "Clichy", "Aleksic", "Mehmet Topal", "İrfan Can Kahveci", "Visca", "Arda Turan"],
    87: [],
    88: ["Dünya Karaciğer Nakli Derneği", "Türkiye", "Yaman Tokat"],
    89: ["Ludovico Einaudi", "İstanbul"],
    90: ["Özgür Öz"],
    91: [],
    92: ["Luis Nani", "Fenerbahçe", "Valencia", "Bade", "Monaco", "Lazio"],
    93: ["İnci Eviner", "Türkiye"],
    94: ["Türkiye", "Ankara", "Gazi Üniversitesi Tıp Fakültesi"],
    95: ["Afrika"],
    96: ["Ryan Reynolds", "Marvel"],
    97: ["Frank Rijkaard", "Galatasaray"],
    98: ["Beşiktaş", "Brugge", "SAİ Kayseri Erciyesspor", "TFF"],
    99: ["Yakup Yavru", "Adana"],
    100: [],
    101: [],
    102: ["TESK"],
    103: ["Ali Perşembe", "CNBC-e"],
    104: ["Ekonomi Koordinasyon Kurulu", "Yıldırım"],
    105: ["Woody Allen"],
    106: ["Didim Belediyesi", "Turizm Araştırmaları Derneği"],
    107: ["TÜİK", "Türkiye", "Necdet Çalışkan"],
    108: ["Emre Aydın", "İrem Gökbudak", "Ntv Radyo"],
    109: ["Facebook"],
    110: ["Uluslararası Uzay İstasyonu"],
    111: ["Facebook"],
    112: ["Altan Dönmez", "Yönetmenler Birliği"],
    113: ["Sabancı Grubu", "Temsa", "İsviçre", "True Value Capital Partner's"],
    114: [],
    115: ["Sağlık Bakanlığı"],
    116: ["Mimar Sinan", "İstanbul", "İBB Kültür AŞ"],
    117: [],
    118: ["ASELSAN"],
    119: ["Manisa", "Celal Bayar Üniversitesi", "Kemal Çelebi", "Celal Bayar Üniversitesi Hafsa Sultan Hastanesi Kardiyoloji ve Radyasyon Onkolojisi Merkezi"],
    120: ["Seddülbahir Kalesi", "Kültür ve Turizm Bakanlığı", "Gelibolu Yarımadası", "Kaşdemir"],
}

GOLD_DEV_ENTITIES = {
    1: (["İstanbul 1. Fikri ve Sınai Haklar Hukuk Mahkemesi", "MKE Ankaragücü", "Galatasaray"], 0.4),
    2: (["Facebook"], 0.1),
    3: (["Hak-İş", "Arslan"], 0.5),
    4: (["Haluk Tolga İlhan"], 0.75),
    5: (["Olcay", "Beşiktaş"], 0.7),
    6: ([], 0.35),
    7: (["Berat Albayrak"], 0.6),
    8: (["Mehmet Adlı"], 0.75),
    9: (["Umberto Eco", "İstanbul", "Orhan Pamuk"], 0.7),
    10: (["Martin Skrtel", "İstanbul", "Fenerbahçe", "İngiltere", "Liverpool"], 0.65),
    11: (["Ankara"], 0.1),
    12: (["İngiltere", "Rolls-Royce"], 0.2),
    13: (["İzmir", "İzmir Büyükşehir Belediyesi Ahmed Adnan Saygun Sanat Merkezi", "Sertap Erener", "Ediz Hafızoğlu", "Marcus Miller"], 0.8),
    14: (["Numan Kurtulmuş", "TRT"], 0.6),
    15: ([], 0.3),
}


def verify_and_save() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"

    test_df = pd.read_csv(data_dir / "tr_news_test_120.csv")
    assert len(test_df) == 120
    missing = []
    ent_col = []
    for _, row in test_df.iterrows():
        rid = int(row["id"])
        ents = GOLD_TEST_ENTITIES[rid]
        low_txt = turkish_lower(row["text"])
        for e in ents:
            if turkish_lower(e) not in low_txt:
                missing.append((rid, e))
        ent_col.append(json.dumps(ents, ensure_ascii=False))
    if missing:
        raise ValueError(f"Entities not found in test text: {missing}")
    test_df["gold_entities"] = ent_col
    test_df.to_csv(data_dir / "tr_news_test_120_gold.csv", index=False, encoding="utf-8-sig")

    dev_df = pd.read_csv(data_dir / "tr_news_dev_15.csv")
    dev_ents, dev_sent = [], []
    for _, row in dev_df.iterrows():
        rid = int(row["id"])
        ents, sent = GOLD_DEV_ENTITIES[rid]
        low_txt = turkish_lower(row["text"])
        for e in ents:
            if turkish_lower(e) not in low_txt:
                missing.append((rid, e))
        dev_ents.append(json.dumps(ents, ensure_ascii=False))
        dev_sent.append(sent)
    if missing:
        raise ValueError(f"Entities not found in dev text: {missing}")
    dev_df["gold_entities"] = dev_ents
    dev_df["sentiment_score"] = dev_sent
    dev_df.to_csv(data_dir / "tr_news_dev_15_gold.csv", index=False, encoding="utf-8-sig")

    total_test_ents = sum(len(v) for v in GOLD_TEST_ENTITIES.values())
    print(f"Verified and saved gold datasets! Test: 120 rows, {total_test_ents} total gold entities.")


if __name__ == "__main__":
    verify_and_save()
