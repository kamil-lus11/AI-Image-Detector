# main.py

# Importujemy niezbędne narzędzia
from transformers import pipeline
from PIL import Image
import argparse # To pozwoli nam uruchamiać skrypt z terminala z parametrami

# --- KONFIGURACJA MODELU ---
# Wybieramy gotowy model z Hugging Face Hub.
# Ten konkretny model (dima806/ai_vs_real_image_detection) jest dobrym przykładem
# modelu wytrenowanego do klasyfikacji obrazów na "prawdziwe" i "sztuczne".
# Możesz w przyszłości spróbować innych modeli, zmieniając tę nazwę.
MODEL_NAME = "dima806/ai_vs_real_image_detection"

def analyze_image(image_path):
    """
    Główna funkcja analizująca.
    Pobiera ścieżkę do pliku, ładuje model i zwraca wynik.
    """
    print(f"🔍 Rozpoczynam analizę obrazu: {image_path}...")
    print("⏳ Ładowanie modelu AI (przy pierwszym uruchomieniu może to potrwać chwilę)...")

    # 1. Ładowanie obrazu
    try:
        image = Image.open(image_path)
        # Konwertujemy na RGB, na wypadek gdyby obraz był w skali szarości lub PNG z przezroczystością
        image = image.convert("RGB")
    except Exception as e:
        print(f"❌ Błąd podczas otwierania obrazu: {e}")
        return

    # 2. Inicjalizacja potoku (pipeline) klasyfikacji obrazów
    # 'pipeline' to super narzędzie od Hugging Face, które automatycznie
    # pobiera model, przygotowuje obraz do analizy i wykonuje predykcję.
    try:
        classifier = pipeline("image-classification", model=MODEL_NAME)
    except Exception as e:
        print(f"❌ Błąd podczas ładowania modelu AI: {e}")
        print("Sprawdź połączenie z internetem.")
        return

    # 3. Wykonanie analizy
    print("🧠 Przetwarzanie obrazu przez sieć neuronową...")
    results = classifier(image)

    # 4. Interpretacja wyników
    # Wyniki to lista słowników, np.: [{'label': 'real', 'score': 0.95}, {'label': 'ai', 'score': 0.05}]
    # Sortujemy je, aby najważniejszy wynik był pierwszy (choć pipeline zwykle już to robi).
    top_result = results[0]
    label = top_result['label']
    score = top_result['score']

    # Formatowanie wyniku na bardziej czytelny (zamiana procentów)
    confidence_percent = round(score * 100, 2)

    print("\n" + "="*40)
    print("📊 WYNIKI ANALIZY")
    print("="*40)

    # Etykiety zależą od modelu. Ten konkretny używa 'real' i 'ai' (lub podobnych).
    # Dostosujmy komunikaty do języka polskiego.
    if "real" in label.lower():
        print(f"✅ Werdykt: ZDJĘCIE PRAWDZIWE (Fotografia)")
    else:
        print(f"🤖 Werdykt: WYGENEROWANE PRZEZ AI")

    print(f"🎯 Pewność modelu: {confidence_percent}%")
    print("="*40 + "\n")

    # Opcjonalnie: pokaż pełne surowe wyniki dla debugowania
    # print("Szczegóły techniczne (surowe dane):", results)

# --- OBSŁUGA URUCHAMIANIA Z TERMINALA ---
if __name__ == "__main__":
    # To pozwala uruchomić skrypt komendą: python main.py ścieżka/do/zdjęcia.jpg
    parser = argparse.ArgumentParser(description="Narzędzie AI do wykrywania wygenerowanych obrazów.")
    parser.add_argument("image_path", help="Ścieżka do pliku obrazu, który chcesz sprawdzić.")
    
    args = parser.parse_args()
    analyze_image(args.image_path)