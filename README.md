# AI Image Detector 🕵️‍♀️🤖

Proste narzędzie w Pythonie, które analizuje zdjęcia i próbuje określić, czy są one prawdziwymi fotografiami, czy zostały wygenerowane przez sztuczną inteligencję.

Projekt wykorzystuje "Transfer Learning" i gotowy model Vision Transformer (ViT) z biblioteki Hugging Face Transformers.

## Jak to działa?

Skrypt ładuje wskazany obraz i przepuszcza go przez sieć neuronową wytrenowaną do odróżniania artefaktów AI od naturalnych cech fotografii.

## Instalacja i uruchomienie

1. Sklonuj repozytorium.
2. Stwórz i aktywuj wirtualne środowisko (zalecane).
3. Zainstaluj zależności:
   ```bash
   pip install -r requirements.txt