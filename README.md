# Porównanie bibliotek gradient boostingu
Projekt 2 – Uczenie Zespołowe. Implementacja planu finalnego z 08.12.2026.

## Instalacja (macOS, Python 3.11 lub 3.12)
```bash
brew install libomp
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python smoke.py
```
Jeśli nie masz Homebrew lub Python 3.11, zainstaluj je wcześniej. Smoke używa sztucznych danych i trzech drzew, nie jest eksperymentem naukowym.

## Uruchamianie
```bash
python run.py --datasets 1063 50 --groups D W P --folds 2 --repeats 1 --out results/pilot
python run.py --datasets 1063 50 --groups S --folds 2 --repeats 1 --trials 3 --out results/pilot_s
python analyze.py --out results/pilot
python run.py --out results/full --threads 1
python analyze.py --out results/full
```
Pełny eksperyment ma 44 zbiory, 10 foldów, 30 prób strojenia, 74840 dopasowań. Może trwać bardzo długo. Można uruchamiać grupy i zbiory osobno z tym samym katalogiem i identycznymi pozostałymi ustawieniami. Nie uruchamiaj dwóch procesów zapisujących te same foldy. Ctrl+C przerywa; ponowienie polecenia wznawia zapisane foldy i próby. Nie zmieniaj kodu ani danych w trakcie wznawiania. OpenML wymaga internetu. W razie błędu nie pomijaj zbioru bez udokumentowania przyczyny.

## Moduły
- `boostbench/config.py`: identyfikatory z tabeli 5, grupy W/P, losowanie log-uniform konfiguracji S. D nie nadpisuje hiperparametrów poza wymaganiami procedury.
- `boostbench/data.py`: pobieranie danych OpenML, kontrola kryteriów, usuwanie stałych kolumn, kodowanie etykiet, jednorazowa próbka warstwowa. One-hot dopasowywany wyłącznie na treningu; kategorie natywne wyrównane do treningu (nieznane kategorie dla HGB/XGB/LGBM stają się brakami, CatBoost dostaje tekst).
- `boostbench/models.py`: fabryka modeli, parametry biblioteczne, CPU, liczba wątków, brak early stopping. W CatBoost jawnie Plain/SymmetricTree w W, żeby P3/P4 były jednoznaczne.
- `run.py`: wspólne podziały, trening, predict_proba, log loss, balanced accuracy, czas samego fit. W S wewnętrzny podział 80/20, wybór minimalnej straty, ponowny trening na całym zewnętrznym treningu. Test nie uczestniczy w wyborze. Zapis atomowy JSON po każdej próbie i foldzie.
- `analyze.py`: średnie tylko z kompletnych foldów, rangi, różnice, testy Wilcoxona dwustronne, Holm dla PB5, wykresy. Dodatnia różnica H1–H4 oznacza kierunek hipotezy; w PB5 dodatnia oznacza wzrost straty po zmianie. Balanced accuracy przekształcona na minus accuracy dla zgodności znaków; jej testy są wyłącznie pomocnicze. Wyniki pilota nie potwierdzają hipotez.
- `smoke.py`: syntetyczny test wszystkich stosowalnych konfiguracji D/W/P na danych numerycznych i mieszanych, z ograniczoną liczbą drzew.

## Wyniki
`metadata.json` zapisuje wersje, seed i ustawienia; `folds/` metryki; `trials/` parametry i wyniki walidacji; `analysis/` CSV, PNG i status hipotez. Czas S rozdzielony na końcowy fit i sumę fitów strojenia; nie obejmuje preprocessingu ani predykcji. Nie commituj surowych danych i dużych wyników.

## Decyzje i ograniczenia
Seed 42, jeden wątek domyślnie, wersje przypięte przez implementatora. W D wyłączono early stopping zgodnie z sekcją 7. P2 usuwa max_bin, bo exact nie używa histogramu. P1 usuwa limit głębokości zgodnie z tabelą 4. W CatBoost natywne statystyki mogą współistnieć z domyślnym one-hot dla małej liczby kategorii; P5 porównuje natywną obsługę z pełnym zewnętrznym one-hot. HGB ma limit 255 kategorii na cechę; jeśli realny zbiór go przekroczy, potrzebna jest uzgodniona zmiana metodologii. Duże drzewa S mogą wymagać dużo RAM. Nie wykonano pełnego benchmarku ani pobierania OpenML w środowisku przygotowania kodu. Smoke sprawdzono na dostępnych wersjach sklearn 1.8.0, XGB 3.1.3, LGBM 4.6.0, CatBoost 1.2.8; pełna instalacja przypiętych zależności wymaga weryfikacji lokalnej. Zapisz użycie AI w deklaracji projektu.

## GitHub
W pustym repozytorium: `git init`, `git add .`, `git commit -m "Implement gradient boosting benchmark"`, `git branch -M main`, `git remote add origin URL`, `git push -u origin main`. W istniejącym repo najpierw je sklonuj, utwórz branch i skopiuj pliki (bez .venv i bez .git), sprawdź git status, commit i push brancha.
