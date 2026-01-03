import streamlit as st
from transformers import pipeline
from PIL import Image

# --- KONFIGURACJA STRONY ---
st.set_page_config(
    page_title="Detektor Obrazów AI",
    page_icon="🕵️‍♀️",
    layout="centered"
)

# --- INTERFEJS UŻYTKOWNIKA (NAGŁÓWEK) ---
# Ważne: Wyświetlamy tytuł PRZED ładowaniem modelu, żeby użytkownik nie widział pustej strony
st.title("🕵️‍♀️ Detektor: Prawda czy AI?")
st.write("Wgraj zdjęcie, aby sprawdzić, czy zostało wykonane aparatem, czy wygenerowane przez sztuczną inteligencję.")

# --- ŁADOWANIE MODELU ---
# Używamy @st.cache_resource, aby model załadował się tylko raz do pamięci RAM.
@st.cache_resource
def load_model():
    # Ten sam model co w wersji konsolowej
    model_name = "dima806/ai_vs_real_image_detection"
    return pipeline("image-classification", model=model_name)

# Wyświetlamy informację o ładowaniu pod tytułem
with st.spinner('⏳ Trwa pobieranie i ładowanie modelu AI (to może chwilę potrwać przy pierwszym uruchomieniu)...'):
    classifier = load_model()

# --- INTERFEJS UŻYTKOWNIKA (RESZTA) ---

# Widget do wgrywania plików
uploaded_file = st.file_uploader("Wybierz plik obrazu (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Wyświetlenie obrazu w aplikacji
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Wgrany obraz', use_column_width=True)

    # 2. Przycisk uruchamiający analizę
    if st.button('🔍 Analizuj obraz'):
        # Pasek postępu (dla efektu wizualnego)
        progress_bar = st.progress(0)
        
        # 3. Predykcja
        results = classifier(image)
        progress_bar.progress(100) # Koniec paska

        # 4. Interpretacja wyników
        top_result = results[0]
        label = top_result['label']
        score = top_result['score']
        confidence = round(score * 100, 2)

        st.divider() # Linia oddzielająca
        
        # Wyświetlanie wyniku w ładnych ramkach
        if "real" in label.lower():
            st.success(f"✅ Werdykt: **PRAWDZIWE ZDJĘCIE**")
            st.write(f"Model jest pewny w **{confidence}%**.")
            # Pasek pewności
            st.progress(score, text="Pewność (Real)")
        else:
            st.error(f"🤖 Werdykt: **WYGENEROWANE PRZEZ AI**")
            st.write(f"Model jest pewny w **{confidence}%**.")
            # Pasek pewności
            st.progress(score, text="Pewność (AI)")

        # Sekcja dla ciekawskich - surowe dane
        with st.expander("Zobacz szczegółowe wyniki"):
            st.json(results)

else:
    st.info("Czekam na wgranie zdjęcia...")

# Stopka
st.markdown("---")
st.caption("Projekt edukacyjny stworzony w Pythonie z użyciem biblioteki Streamlit i Hugging Face.")