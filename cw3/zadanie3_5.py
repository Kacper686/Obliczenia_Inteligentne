
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# -----------------------------------------
# PARAMETRY KLASYFIKACJI
# -----------------------------------------

PLIK_CSV = r"C:\Users\kacpe\Documents\Obliczenia_Inteligentne\cw3\cechy_glcm.csv"

# Procent danych przeznaczonych do testowania
ROZMIAR_TESTOWY = 0.25

# Ziarno losowości - zapewnia powtarzalność wyników
RANDOM_STATE = 42


# -----------------------------------------
# WCZYTANIE DANYCH
# -----------------------------------------

def klasyfikacja(plik_csv=PLIK_CSV, rozmiar_testowy=ROZMIAR_TESTOWY, random_state=RANDOM_STATE):

    # Wczytanie danych z pliku CSV
    dane = pd.read_csv(plik_csv, encoding="utf-8-sig")

    print("Wczytano zbiór danych.")
    print(f"Liczba próbek: {len(dane)}")

    # Sprawdzenie obecności kolumny kategorii
    if "kategoria" not in dane.columns:
        raise ValueError(
            "W pliku CSV brakuje kolumny 'kategoria'."
        )

    # -----------------------------------------
    # PRZYGOTOWANIE DANYCH
    # -----------------------------------------

    # Usunięcie wierszy bez przypisanej kategorii
    dane = dane.dropna(subset=["kategoria"]).copy()

    # Etykiety klas, czyli kategorie tekstur
    y = dane["kategoria"].astype(str).str.strip()

    # Pobranie kolumn zawierających cechy tekstury
    # Pomijamy kategorię i nazwę pliku
    X = dane.drop(
        columns=["kategoria", "plik"],
        errors="ignore"
    )

    # Konwersja wartości cech na liczby
    X = X.apply(pd.to_numeric, errors="coerce")

    # Usunięcie ewentualnych niepoprawnych wartości
    poprawne = (
        (y != "")
        & X.notna().all(axis=1)
        & np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
    )

    X = X.loc[poprawne]
    y = y.loc[poprawne]

    if X.empty:
        raise ValueError("Brak poprawnych danych do klasyfikacji.")

    print(f"Liczba wykorzystanych cech: {X.shape[1]}")

    # -----------------------------------------
    # PODZIAŁ NA ZBIÓR TRENINGOWY I TESTOWY
    # -----------------------------------------

    liczba_klas = y.nunique()
    liczba_testowych = int(
        np.ceil(len(y) * ROZMIAR_TESTOWY)
    )
    liczba_treningowych = len(y) - liczba_testowych

    # Sprawdzenie, czy każda klasa ma wystarczająco
    # dużo próbek do podziału
    if (y.value_counts() < 2).any():
        raise ValueError(
            "Każda kategoria musi mieć przynajmniej "
            "2 próbki."
        )

    if (
        liczba_testowych < liczba_klas
        or liczba_treningowych < liczba_klas
    ):
        raise ValueError(
            "Za mało próbek, aby podzielić dane "
            "z zachowaniem wszystkich kategorii. "
            "Zwiększ liczbę próbek lub zmień proporcje podziału."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=ROZMIAR_TESTOWY,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nPodział danych:")
    print(f"Zbiór treningowy: {len(X_train)} próbek")
    print(f"Zbiór testowy: {len(X_test)} próbek")

    # -----------------------------------------
    # UTWORZENIE KLASYFIKATORA SVM
    # -----------------------------------------

    model = Pipeline([
        ("skalowanie", StandardScaler()),
        ("klasyfikator", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale"
        ))
    ])

    # -----------------------------------------
    # UCZENIE KLASYFIKATORA
    # -----------------------------------------

    print("\nRozpoczęto uczenie klasyfikatora...")

    model.fit(X_train, y_train)

    print("Zakończono uczenie klasyfikatora.")

    # -----------------------------------------
    # TESTOWANIE KLASYFIKATORA
    # -----------------------------------------

    print("\nRozpoczęto testowanie...")

    # Przewidywanie kategorii dla próbek testowych
    y_pred = model.predict(X_test)

    # -----------------------------------------
    # OBLICZANIE DOKŁADNOŚCI
    # -----------------------------------------

    accuracy = accuracy_score(y_test, y_pred)

    print("\n===================================")
    print("WYNIKI KLASYFIKACJI")
    print("===================================")

    print(f"Dokładność klasyfikatora: {accuracy * 100:.2f}%")

    # -----------------------------------------
    # DODATKOWE WYNIKI KLASYFIKACJI
    # -----------------------------------------

    print("\nRaport klasyfikacji:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    print("Macierz pomyłek:")

    macierz = confusion_matrix(
        y_test,
        y_pred,
        labels=sorted(y.unique())
    )

    macierz_df = pd.DataFrame(
        macierz,
        index=sorted(y.unique()),
        columns=sorted(y.unique())
    )

    print(macierz_df)

    print("\nZakończono klasyfikację.")


# -----------------------------------------
# URUCHOMIENIE PROGRAMU
# -----------------------------------------

if __name__ == "__main__":

    klasyfikacja()
