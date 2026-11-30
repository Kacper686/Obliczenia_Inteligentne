
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image
from skimage.feature import graycomatrix, graycoprops


# -----------------------------------------
# PARAMETRY OBLICZANIA CECH TEKSTURY
# -----------------------------------------

# Odległości pikseli
ODLEGLOSCI = [1, 3, 5]

# Kierunki podane w stopniach
KATY_STOPNIE = [0, 45, 90, 135]

# Konwersja stopni na radiany
KATY_RAD = np.deg2rad(KATY_STOPNIE)

# Nazwy wymaganych cech tekstury
CECHY = [
    "dissimilarity",
    "correlation",
    "contrast",
    "energy",
    "homogeneity",
    "ASM"
]


# -----------------------------------------
# FUNKCJA OBLICZAJĄCA CECHY GLCM
# -----------------------------------------

def wyznacz_cechy_glcm(sciezka_obraz, poziomy=64):
    """
    Wczytuje obraz, zamienia go na skalę szarości,
    zmniejsza liczbę poziomów jasności i wyznacza
    cechy tekstury na podstawie macierzy GLCM.

    Parametry:
    sciezka_obraz - ścieżka do pliku JPG,
    poziomy - liczba poziomów jasności (domyślnie 64).

    Zwraca:
    słownik zawierający wyznaczone cechy tekstury.
    """

    if not 2 <= poziomy <= 256:
        raise ValueError(
            "Liczba poziomów musi mieścić się w zakresie 2-256."
        )

    # 1. Wczytanie obrazu
    with Image.open(sciezka_obraz) as obraz:

        # 2. Konwersja obrazu do skali szarości
        obraz_szary = obraz.convert("L")

        # Zamiana obrazu na tablicę NumPy
        macierz_obraz = np.asarray(
            obraz_szary,
            dtype=np.uint8
        )

    # 3. Zmniejszenie liczby poziomów jasności
    # Oryginalnie obraz posiada 256 poziomów (0-255).
    # Po kwantyzacji będzie posiadał np. 64 poziomy (0-63).

    obraz_kwantyzowany = (
        macierz_obraz.astype(np.uint16) * poziomy // 256
    ).astype(np.uint8)

    # 4. Wyznaczenie macierzy współwystępowania GLCM

    glcm = graycomatrix(
        obraz_kwantyzowany,
        distances=ODLEGLOSCI,
        angles=KATY_RAD,
        levels=poziomy,
        symmetric=True,
        normed=True
    )

    # 5. Obliczenie cech tekstury
    wyniki = {}

    for cecha in CECHY:

        # Obliczenie wybranej cechy dla wszystkich
        # odległości i kierunków
        wartosci = graycoprops(glcm, cecha)

        # Przejście po odległościach i kierunkach
        for i, odleglosc in enumerate(ODLEGLOSCI):

            for j, kat in enumerate(KATY_STOPNIE):

                nazwa_cechy = (
                    f"{cecha}_d{odleglosc}_kat{kat}"
                )

                wyniki[nazwa_cechy] = float(
                    wartosci[i, j]
                )

    return wyniki


# -----------------------------------------
# FUNKCJA TWORZĄCA ZBIÓR DANYCH I PLIK CSV
# -----------------------------------------

def utworz_zbior_danych(
    katalog_probki="probki",
    plik_csv="cechy_glcm.csv",
    poziomy=64
):
    """
    Wczytuje próbki tekstur z katalogów kategorii,
    wyznacza dla nich cechy GLCM i zapisuje
    wszystkie wyniki do pliku CSV.

    Parametry:
    katalog_probki - katalog zawierający próbki tekstur,
    plik_csv - nazwa pliku wynikowego CSV,
    poziomy - liczba poziomów jasności.
    """

    katalog_probki = Path(katalog_probki)
    plik_csv = Path(plik_csv)

    # Sprawdzenie istnienia katalogu wejściowego
    if not katalog_probki.is_dir():
        raise FileNotFoundError(
            f"Nie znaleziono katalogu: {katalog_probki}"
        )

    # Lista przechowująca wszystkie wektory cech
    dane = []

    # Przejście po folderach poszczególnych kategorii
    for folder_kategorii in sorted(katalog_probki.iterdir()):

        if not folder_kategorii.is_dir():
            continue

        # Nazwa kategorii tekstury
        kategoria = folder_kategorii.name

        print(f"\nKategoria: {kategoria}")

        # Wyszukiwanie plików JPG i JPEG
        pliki = sorted(
            plik for plik in folder_kategorii.rglob("*")
            if plik.is_file()
            and plik.suffix.lower() in [".jpg", ".jpeg"]
        )

        # Przetwarzanie kolejnych próbek
        for plik in pliki:

            try:

                # Obliczenie cech GLCM
                cechy = wyznacz_cechy_glcm(
                    plik,
                    poziomy=poziomy
                )

                # Utworzenie wektora danych
                wektor = {
                    "kategoria": kategoria,
                    "plik": str(
                        plik.relative_to(katalog_probki)
                    )
                }

                # Dołączenie obliczonych cech
                wektor.update(cechy)

                # Dodanie wektora do zbioru danych
                dane.append(wektor)

                print(f"Przetworzono: {plik.name}")

            except (OSError, ValueError) as blad:

                print(
                    f"Nie udało się przetworzyć "
                    f"{plik.name}: {blad}"
                )

    # Sprawdzenie, czy znaleziono próbki
    if not dane:
        raise RuntimeError(
            "Nie znaleziono żadnych poprawnych próbek JPG."
        )

    # 6. Utworzenie tabeli Pandas
    df = pd.DataFrame(dane)

    # Ustawienie kategorii i nazwy pliku na początku tabeli
    kolumny_poczatkowe = ["kategoria", "plik"]

    pozostale_kolumny = [
        kolumna for kolumna in df.columns
        if kolumna not in kolumny_poczatkowe
    ]

    df = df[kolumny_poczatkowe + pozostale_kolumny]

    # Utworzenie katalogu wyjściowego, jeżeli nie istnieje
    plik_csv.parent.mkdir(parents=True, exist_ok=True)

    # 7. Zapis zbioru danych do pliku CSV
    df.to_csv(
        plik_csv,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n---------------------------------")
    print("ZAKOŃCZONO OBLICZANIE CECH GLCM")
    print("---------------------------------")

    print(f"Liczba przetworzonych próbek: {len(df)}")
    print(f"Liczba cech tekstury: {len(CECHY) * len(ODLEGLOSCI) * len(KATY_STOPNIE)}")
    print(f"Zapisano plik: {plik_csv}")


# -----------------------------------------
# URUCHOMIENIE PROGRAMU
# -----------------------------------------

if __name__ == "__main__":

    utworz_zbior_danych(
        katalog_probki=r"C:\Users\kacpe\Documents\Obliczenia_Inteligentne\cw3\probki",
        plik_csv=r"C:\Users\kacpe\Documents\Obliczenia_Inteligentne\cw3\cechy_glcm.csv",
        poziomy=64
    )
