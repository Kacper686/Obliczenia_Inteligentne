
from PIL import Image
from pathlib import Path


def wytnij_probki(
    katalog_wejsciowy,
    katalog_wyjsciowy,
    image_size=(1538, 2048),
    patch_size=(128, 128),
    step=None
):
    """
    Wczytuje zdjęcia JPG z podkatalogów, wycina próbki tekstury
    i zapisuje je w osobnych katalogach.

    image_size - docelowy rozmiar obrazu (szerokość, wysokość).
                 None oznacza oryginalny rozmiar zdjęcia.
    patch_size - rozmiar wycinanej próbki (szerokość, wysokość).
    step       - krok przesuwania okna wycinającego.
                 None oznacza brak nakładania się próbek.
    """

    katalog_wejsciowy = Path(katalog_wejsciowy)
    katalog_wyjsciowy = Path(katalog_wyjsciowy)

    szer_probki, wys_probki = patch_size

    if step is None:
        step = patch_size

    krok_x, krok_y = step

    if szer_probki <= 0 or wys_probki <= 0:
        raise ValueError("Rozmiar próbki musi być większy od zera.")

    if krok_x <= 0 or krok_y <= 0:
        raise ValueError("Krok wycinania musi być większy od zera.")

    if image_size is not None:
        if image_size[0] <= 0 or image_size[1] <= 0:
            raise ValueError("Rozmiar obrazu musi być większy od zera.")

    if not katalog_wejsciowy.is_dir():
        raise FileNotFoundError(
            f"Nie znaleziono katalogu: {katalog_wejsciowy}"
        )

    katalog_wyjsciowy.mkdir(parents=True, exist_ok=True)

    # Każdy podkatalog oznacza inną kategorię tekstury
    for folder_kategorii in sorted(katalog_wejsciowy.iterdir()):

        if not folder_kategorii.is_dir():
            continue

        nazwa_kategorii = folder_kategorii.name

        # Tworzymy folder na próbki danej kategorii
        folder_wynikowy = katalog_wyjsciowy / nazwa_kategorii
        folder_wynikowy.mkdir(parents=True, exist_ok=True)

        # Wyszukujemy pliki JPG i JPEG
        pliki = sorted(
            plik for plik in folder_kategorii.rglob("*")
            if plik.is_file()
            and plik.suffix.lower() in [".jpg", ".jpeg"]
        )

        print(f"\nKategoria: {nazwa_kategorii}")

        for plik in pliki:
            try:
                with Image.open(plik) as obraz:

                    # Konwersja do RGB, aby zapis JPG był poprawny
                    obraz = obraz.convert("RGB")

                    # Opcjonalna zmiana rozmiaru obrazu
                    if image_size is not None:
                        obraz = obraz.resize(
                            image_size,
                            Image.Resampling.LANCZOS
                        )

                    szer, wys = obraz.size

                    # Sprawdzamy, czy obraz jest wystarczająco duży
                    if szer < szer_probki or wys < wys_probki:
                        print(f"Pominięto zbyt mały obraz: {plik}")
                        continue

                    licznik = 0

                    # Wycinanie kolejnych fragmentów obrazu
                    for y in range(0, wys - wys_probki + 1, krok_y):
                        for x in range(0, szer - szer_probki + 1, krok_x):

                            fragment = obraz.crop((
                                x,
                                y,
                                x + szer_probki,
                                y + wys_probki
                            ))

                            licznik += 1

                            nazwa_pliku = (
                                f"{plik.stem}_probka_{licznik}.jpg"
                            )

                            sciezka_zapisu = (
                                folder_wynikowy / nazwa_pliku
                            )

                            fragment.save(
                                sciezka_zapisu,
                                "JPEG",
                                quality=95
                            )

                    print(
                        f"Zdjęcie: {plik.name} - "
                        f"zapisano {licznik} próbek"
                    )

            except (OSError, ValueError) as blad:
                print(f"Nie udało się przetworzyć {plik}: {blad}")

    print("\nZakończono wycinanie próbek!")


# Uruchomienie programu
if __name__ == "__main__":

    wytnij_probki(
        katalog_wejsciowy=r"C:\Users\kacpe\Documents\Obliczenia_Inteligentne\cw3\zdjecia",
        katalog_wyjsciowy=r"C:\Users\kacpe\Documents\Obliczenia_Inteligentne\cw3\probki",
        image_size=None,
        patch_size=(128, 128)
    )
