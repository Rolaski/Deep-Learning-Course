# Materiały do sprawozdania: Lab 03–07

Wyniki, których wymagają sekcje „Do sprawozdania końcowego” w notebookach. Wszystkie liczby pochodzą z pełnego trybu (bez `--fast`), a wykresy z katalogu `outputs/`. Jeśli nie podano inaczej, wynik pochodzi z jednego uruchomienia z ziarnem 42. Powtórzenia dla innych ziaren i eksperyment z harmonogramem cosinusowym (Lab 04) wykonano osobno, poza menu labów.

Sprawozdanie końcowe (poza repozytorium) zawiera wybór tych wyników oraz mini-projekt, wnioski, bibliografię i oświadczenie.

**Środowisko:** Python 3.12.3, TensorFlow 2.20.0, Keras 3.15.1, PyTorch 2.8.0, scikit-learn 1.9.1, NumPy 2.5.4, NVIDIA GeForce RTX 4050 Laptop GPU (kontener Docker).

- [Lab 03: trening sieci w Keras](#lab-03-trening-sieci-w-keras)
- [Lab 04: CNN i transfer learning](#lab-04-cnn-i-transfer-learning)
- [Lab 05: dane tabelaryczne w PyTorch](#lab-05-dane-tabelaryczne-w-pytorch)
- [Lab 06: redukcja wymiarowości i autoenkodery](#lab-06-redukcja-wymiarowości-i-autoenkodery)
- [Lab 07: VAE i GAN](#lab-07-vae-i-gan)

## Lab 03: trening sieci w Keras

**Krzywe uczenia MLP na Fashion-MNIST (zadanie 1.1).** Dokładność testowa: 0,8805 (235 146 parametrów).

![Krzywe uczenia MLP 256-128](images/lab03_mlp_history.png)

Strata walidacyjna jest najmniejsza w epoce 5 (0,338). Później strata treningowa nadal spada, a walidacyjna przestaje, więc od epoki 6 sieć zaczyna się przeuczać. Przeuczenie jest łagodne: dokładność walidacyjna nie spada, ale odległość od treningowej rośnie do ok. 0,05. Najczęściej mylone są koszula, T-shirt i sweter, które w obrazie 28x28 mają prawie ten sam zarys.

**Regresja na California Housing (zadanie 2.2).** Metryki na zbiorze testowym, w setkach tysięcy dolarów.

| Model | MAE | RMSE |
|---|---|---|
| średnia (baseline) | 0,905 | 1,145 |
| regresja liniowa | 0,533 | 0,750 |
| MLP 64-64 | **0,358** | **0,528** |

![Wartość prawdziwa i predykcja MLP](images/lab03_regression_scatter.png)

MLP zmniejsza MAE o 33% względem regresji liniowej, bo zależność ceny m.in. od położenia jest nieliniowa. Pionowy pas przy 5,0 to ceny ucięte w zbiorze danych. Model zwykle przewiduje tam mniej niż 5,0, a prawdziwych cen nie znamy, więc błędu w tym zakresie nie da się rzetelnie ocenić.

**Porównanie optymalizatorów (zadanie 4.1).**

| Optymalizator | Najlepsza dokładność walidacyjna (10 epok) |
|---|---|
| SGD, lr = 0,01 | 0,835 |
| SGD + momentum 0,9 | 0,875 |
| RMSprop, lr = 0,001 | **0,884** |
| Adam, lr = 0,001 | 0,881 |

![Porównanie optymalizatorów](images/lab03_optimizers.png)

SGD bez momentum uczy się najwolniej i po 10 epokach nadal się poprawia. Momentum sumuje zgodne gradienty, a RMSprop i Adam dodatkowo skalują krok osobno dla każdej wagi. Różnica między RMSprop i Adamem (0,003) jest zbyt mała, aby na podstawie jednego uruchomienia wskazać lepszy.

**Regularyzacja: hipoteza i jej weryfikacja (zadania 5.1 i 5.2).** Hipoteza: *BatchNorm przyspieszy trening, ale słabiej niż Dropout ograniczy lukę train-val; Dropout i L2 zmniejszą wzrost straty walidacyjnej.*

| Wariant | Najlepsza dokładność wal. | Luka train-val (ost. 10 epok) | Wzrost val_loss od minimum | Epoka z 95% dokładności tren. |
|---|---|---|---|---|
| bez regularyzacji | 0,815 | 0,181 | 0,52 | 17 |
| Dropout 0,5 | **0,819** | **0,097** | **0,17** | nie osiągnął |
| L2 1e-3 | 0,808 | 0,182 | 0,18 | 19 |
| BatchNorm | 0,814 | 0,186 | 0,22 | **4** |
| BatchNorm + Dropout 0,3 | 0,810 | 0,209 | 0,46 | 10 |

![Strata walidacyjna i regularyzacja](images/lab03_regularization.png)

Hipoteza potwierdzona: BatchNorm osiąga 95% dokładności treningowej ponad cztery razy szybciej, ale nie zmniejsza luki, a Dropout i L2 ograniczają wzrost straty. Strata L2 zawiera karę za wagi, więc na wykresie porównujemy jej przebieg, a nie poziom.

Powtórzenie trzech wariantów dla ziaren 42, 1 i 2 (luka z ostatnich 10 epok, średnia ± odch. std.):

| Wariant | Luka train-val | Wzrost val_loss |
|---|---|---|
| bez regularyzacji | 0,186 ± 0,005 | 0,61 ± 0,13 |
| Dropout 0,5 | 0,105 ± 0,005 | 0,17 ± 0,01 |
| L2 1e-3 | 0,180 ± 0,004 | 0,19 ± 0,19 |

Dropout wyraźnie zmniejsza lukę w każdym uruchomieniu. L2 o tej sile ogranicza wzrost straty, ale lukę zmniejsza tylko śladowo, a w ostatniej epoce bywa ona nawet większa niż bez regularyzacji.

**Uwaga o early stopping (zadanie 3.1).** Dla dwóch z trzech ziaren trening wykorzystał wszystkie 200 epok, a dla trzeciego zatrzymał się po 62. `ReduceLROnPlateau` zmniejszył learning rate do 1e-5, więc strata walidacyjna malała o tysięczne części, a `EarlyStopping` z domyślnym `min_delta=0` uznaje każdą taką zmianę za poprawę. MAE wynosi 0,366, czyli dodatkowe epoki nie poprawiły wyniku z zadania 2.2 (0,358).

**Propozycja usprawnienia (niesprawdzona).** `EarlyStopping(min_delta=1e-3)` skróciłby trening bez wyraźnej straty jakości, bo druga połowa epok poprawiła stratę tylko o 0,0013. Silniejsza kara L2 albo AdamW z osobnym `weight_decay` mogłyby zmniejszyć także lukę train-val.

## Lab 04: CNN i transfer learning

**MLP i CNN na Fashion-MNIST (zadanie 2.1).** Hipoteza: *CNN osiągnie wyższą dokładność testową niż MLP 256-128, choć będzie mieć więcej parametrów, bo większość z nich należy do warstwy gęstej po `Flatten`.*

| Model | Parametry | Dokładność testowa |
|---|---|---|
| MLP 256-128 | 235 146 | 0,877 |
| CNN | 421 642 | **0,910** |

Hipoteza potwierdzona. CNN zyskuje 3 p.p., bo korzysta z sąsiedztwa pikseli, a z 421 642 parametrów aż 401 536 należy do jednej warstwy gęstej. Trzy powtórzenia CNN (ziarna 42, 1 i 2) dały 0,915 ± 0,003. Wynik głównego uruchomienia (0,9097) jest więc na dole tego zakresu, tuż pod progiem 0,91 z notebooka.

**Wpływ augmentacji, BatchNorm i Dropoutu na CIFAR-10 (zadanie 3.1).**

![CNN baseline](images/lab04_baseline_history.png)
![CNN z BatchNorm, Dropoutem i augmentacją](images/lab04_regularized_history.png)

Baseline przeucza się od 8. epoki: strata walidacyjna rośnie, a luka dokładności dochodzi do 17 p.p. Po dodaniu augmentacji, BatchNorm i Dropoutu dokładność testowa rośnie z 0,707 do 0,801, a walidacja jest nawet o ok. 3 p.p. lepsza od treningu. To nie błąd: Dropout i augmentacja utrudniają zadanie tylko w treningu. Kosztem jest dłuższy trening (40 epok zamiast 15).

**Zestawienie modeli CIFAR-10 (zadania 4.1 i 6.3).**

| Model | Parametry | Dokładność testowa | Obrazy treningowe | Obrazy testowe |
|---|---|---|---|---|
| CNN baseline | 356 810 | 0,707 | 45 000 | 10 000 |
| CNN + BN + Dropout + augmentacja | 552 362 | 0,801 | 45 000 | 10 000 |
| mini-ResNet | **309 994** | 0,785 | 45 000 | 10 000 |
| MobileNetV2, zamrożona baza | 2 270 794 (uczone 12 810) | 0,833 | 9 000 | 2 000 |
| MobileNetV2, fine-tuning | 2 270 794 (uczone 1 539 210) | **0,846** | 9 000 | 2 000 |

Modele transferowe oceniano na losowym podzbiorze 2000 obrazów. Błąd standardowy dokładności wynosi tam ok. 0,8 p.p., a na pełnym teście ok. 0,4 p.p. Zysk z fine-tuningu (1,4 p.p.) jest więc niewielki wobec niepewności, ale przewaga transferu nad CNN od zera jest wyraźna, mimo pięć razy mniejszego zbioru treningowego.

**Mini-ResNet i sprawdzone usprawnienie (zadanie 4.1).** Mini-ResNet ma 1,8 razy mniej parametrów niż CNN z zadania 3.1, głównie dzięki `GlobalAveragePooling2D` zamiast `Flatten`. W głównym uruchomieniu osiągnął 0,785, czyli mniej niż oczekiwane 0,80. `ReduceLROnPlateau` reaguje na wahania straty walidacyjnej i zmniejszył learning rate z 1e-3 do 8e-6, więc od ok. 25. epoki sieć prawie się nie uczyła.

Propozycja: zastąpić go harmonogramem `CosineDecay` (od 1e-3 do 0 przez 40 epok, bez early stopping, z przywróceniem najlepszych wag). Learning rate maleje wtedy płynnie i nie zależy od szumu walidacji.

| Ziarno | ReduceLROnPlateau | CosineDecay |
|---|---|---|
| 42 | 0,785 | 0,815 |
| 1 | 0,801 | 0,816 |
| 2 | 0,819 | 0,821 |
| **średnia ± odch. std.** | 0,801 ± 0,017 | **0,817 ± 0,003** |

Harmonogram cosinusowy był lepszy dla każdego ziarna, średnio o 1,6 p.p., i dał bardziej powtarzalne wyniki. Tak samo wypada porównanie średnich na walidacji (0,822 wobec 0,808). Zysk waha się jednak od 0,2 do 3,0 p.p., więc trzy ziarna to za mało, aby uznać go za statystycznie potwierdzony.

**Macierz pomyłek modelu transferowego (zadanie 6.3).**

![Macierz pomyłek MobileNetV2](images/lab04_transfer_confusion.png)

Najczęstsze pomyłki to pies → kot (29) i kot → jeleń (22). Zwierzęta mają zbliżone kolory i tło, a ich poza zmienia się bardziej niż cechy gatunku. Pojazdy są rozpoznawane lepiej: czułość wynosi 0,92–0,95 dla samochodu, statku i ciężarówki, a 0,72–0,74 dla kota, ptaka i psa. Obrazy 32x32 są tylko powiększane do 96x96, więc drobnych szczegółów nie ma już w danych.

**Mapy cech (zadanie 5.1).**

![Płytkie i głębokie mapy cech](images/lab04_feature_maps.png)

Mapy pierwszej warstwy (32x32) przypominają obraz: widać krawędzie kadłuba, napisu i podłoża. Mapy ostatniej warstwy splotowej (8x8) są zgrubne i nieczytelne dla człowieka, bo każdy ich piksel opisuje duży fragment obrazu.

**Grad-CAM (zadanie dodatkowe).**

![Grad-CAM](images/lab04_grad_cam.png)

Dla żab i kota model patrzy na zwierzę. Samolot w czwartym wierszu został uznany za statek, a mapa pokazuje dlaczego: decyzja opiera się na ciemnym pasie podłoża, a nie na sylwetce.

## Lab 05: dane tabelaryczne w PyTorch

**Porównanie modeli.** Oba zestawy metryk policzono na zbiorze testowym, użytym tylko raz, do raportu. Próg klasyfikacji wynosi 0,5.

| Breast Cancer (114 próbek) | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| MLP | **0,997** | **0,996** | **0,015** |
| RandomForest | 0,997 | 0,995 | 0,031 |
| LogReg | 0,995 | 0,994 | 0,021 |
| HistGB | 0,990 | 0,987 | 0,027 |

| California Housing (4128 próbek) | MAE | RMSE | R² |
|---|---|---|---|
| HistGB | **0,313** | **0,467** | **0,834** |
| MLP | 0,338 | 0,505 | 0,805 |
| Ridge | 0,533 | 0,749 | 0,571 |
| Dummy (średnia) | 0,905 | 1,145 | 0,000 |

Na małym zbiorze medycznym różnice AUC są zbyt małe, aby wskazać zwycięzcę. W regresji MLP wyraźnie wygrywa z modelem liniowym, ale przegrywa z drzewami, co jest typowe dla danych tabelarycznych średniej wielkości.

**Weryfikacja hipotezy (zadanie 6.1).** Hipoteza: *MLP ma wyższe ROC-AUC niż regresja logistyczna na Breast Cancer.*

| Wielkość (5 foldów) | Średnia | Skorygowany 95% CI |
|---|---|---|
| AUC MLP | 0,9943 | [0,981; 1,000] (obcięty; górna granica wychodziła 1,008) |
| AUC MLP - LogReg | -0,0014 | [-0,0058; 0,0029] |

![MLP i regresja logistyczna na tych samych foldach](images/lab05_paired_folds.png)

Przedział różnicy zawiera 0, więc dane nie potwierdzają hipotezy. Przekroczenie jedynki pokazuje, że przybliżenie rozkładem t jest zgrubne przy wynikach bliskich 1.

**Wyciek przy selekcji cech (zadanie 5.1).**

![Selekcja cech na czystym szumie](images/lab05_selection_leakage.png)

Dane są czystym szumem, więc prawdziwa dokładność wynosi 0,5. Selekcja 20 cech przed walidacją krzyżową daje 0,90, a w każdym foldzie osobno 0,47. Selekcja na całym zbiorze widzi etykiety foldów testowych i wybiera cechy, które przypadkiem do nich pasują. Efekt rośnie z liczbą cech, bo każda wnosi własną przypadkową korelację.

**Dobór progu i kalibracja (zadania 3.1 i 3.2) jako usprawnienie.**

| Próg (test) | Czułość | Precyzja | Specyficzność |
|---|---|---|---|
| 0,5 | 0,952 | 0,976 | 0,986 |
| 0,039 (wybrany na walidacji) | 1,000 | 0,857 | 0,903 |

![Precision i recall w funkcji progu](images/lab05_threshold.png)
![Krzywe kalibracji](images/lab05_calibration.png)

Niższy próg wykrywa wszystkie 42 przypadki złośliwe kosztem 7 fałszywych alarmów zamiast 1. Próg leży na krawędzi warunku, a jedna pacjentka zmienia czułość o 2,4 p.p., więc bezpieczniej byłoby wybrać wyższy cel na walidacji. Skalowanie Platta nie pomogło: Brier wzrósł z 0,015 do 0,018, bo MLP był już dobrze skalibrowany, a kalibrator dopasowano na 114 próbkach. AUC się nie zmieniło.

**Analiza reszt (zadanie 4.1).**

![Analiza reszt MLP](images/lab05_residuals.png)

Cel jest ucięty na 5,0 (4,5% dzielnic testowych). Tworzą one poziomą linię na pierwszym wykresie i ukośną na drugim, a ich średnia reszta to +0,66 wobec -0,03 dla pozostałych. Rozrzut reszt rośnie z ceną, od 0,32 do 0,67. Prawdziwe ceny uciętych dzielnic nie są znane, więc metryki opisują tylko dane po ucięciu.

## Lab 06: redukcja wymiarowości i autoenkodery

**PCA i LDA (zadania 2.1 i 3.1).**

![Skumulowana wyjaśniona wariancja PCA](images/lab06_explained_variance.png)
![PCA, SVD i LDA w 2D](images/lab06_pca_svd_lda.png)

90% wariancji wymaga 87 składowych, a 95% 154, czyli MNIST ma znacznie mniej istotnych wymiarów niż 784. Dwie pierwsze składowe opisują tylko 16,8%, dlatego klasy na wykresie PCA się nakładają. LDA rozdziela je lepiej, ale korzysta z etykiet, więc porównanie nie jest uczciwe wobec PCA.

**Weryfikacja hipotezy (zadanie 5.1).** Hipoteza: *nieliniowy autoenkoder ma mniejszy błąd niż PCA przy każdym wymiarze d, a przewaga jest największa dla małych d.*

| d | MSE PCA | MSE AE | PCA / AE |
|---|---|---|---|
| 2 | 0,0557 | 0,0386 | 1,44 |
| 4 | 0,0479 | 0,0284 | 1,69 |
| 8 | 0,0374 | 0,0169 | 2,22 |
| 16 | 0,0269 | 0,0100 | **2,69** |
| 32 | 0,0168 | 0,0065 | 2,59 |
| 64 | 0,0090 | 0,0048 | 1,89 |

![MSE w funkcji wymiaru](images/lab06_mse_vs_dimension.png)

Hipoteza potwierdzona częściowo. Autoenkoder wygrywa przy każdym d, ale jego względna przewaga jest największa dla d = 16, a bezwzględna dla d = 8. Dwa wymiary to za mało dla obu metod.

**Klasteryzacja (zadanie 7.1).**

| Przestrzeń | ARI | NMI |
|---|---|---|
| AE 32 | 0,414 | 0,525 |
| piksele | 0,414 | 0,512 |
| PCA 32 | 0,408 | 0,508 |
| PCA 2 | 0,249 | 0,360 |
| AE 2 | 0,226 | 0,449 |

![Wyniki k-means](images/lab06_clustering_scores.png)

Latent autoenkodera nie jest wyraźnie lepszy od pikseli. Dla trzech ziaren ARI wynosi 0,41–0,44, a notebook sugerował 0,5–0,7. Autoenkoder minimalizuje błąd rekonstrukcji i nic nie zmusza go do grupowania klas, a k-means zakłada kuliste skupienia. Cyfry 4, 7 i 9 trafiają do wspólnych skupień.

**Detekcja anomalii (zadania 10.1 i dodatkowe).**

| Anomalia | ROC-AUC |
|---|---|
| 0 | 0,89 |
| 9 | 0,61 (0,60–0,66 dla trzech ziaren) |
| 1 | 0,30 |

![Detekcja dziewiątki](images/lab06_anomaly_detection.png)

Wynik dla dziewiątki jest lepszy od losowego, ale niższy niż 0,8–0,9 z notebooka. Błąd rekonstrukcji mierzy też złożoność obrazu. Dziewiątka przypomina znane modelowi 4 i 7, więc jest odtwarzana lepiej niż normalne cyfry 2, 5 i 8. Jedynka jest tak prosta, że model odtwarza ją dobrze, choć jej nie widział.

**Propozycja usprawnienia.** Zamiast samego błędu rekonstrukcji można użyć odległości od najbliższych sąsiadów w przestrzeni latentnej zbioru treningowego. Taka miara nie zależy wprost od złożoności obrazu, która psuje wynik dla cyfry 1. Propozycję sprawdza na zbiorze Fashion-MNIST mini-projekt: średnie ROC-AUC się nie poprawiło (-0,003), a zysk zależy od klasy.

## Lab 07: VAE i GAN

**Przestrzeń latentna VAE (zadania 2.1 i 2.2).** Po 30 epokach strata wynosi 149,9, w tym KL 6,5.

![Przestrzeń latentna VAE](images/lab07_latent_space.png)

Przestrzeń jest dość regularna: kody skupiają się wokół zera, a siatka dekodera zmienia cyfry płynnie i prawie bez pustych obszarów. Zera leżą w lewym górnym rogu, jedynki po prawej, a 2, 3, 5, 6 i 8 blisko środka. Cyfry 4, 7 i 9 zajmują wspólny obszar u dołu, bo mają podobny kształt, a dwa wymiary nie wystarczają, by je rozdzielić.

**Weryfikacja hipotezy o β (zadanie 2.4).** Hipoteza: *większe β poprawia regularność przestrzeni latentnej kosztem rekonstrukcji.*

| β | Rekonstrukcja | KL |
|---|---|---|
| 0,1 | 147,9 | 12,6 |
| 1 | 150,0 | 6,5 |
| 4 | 154,4 | 3,8 |

![Przestrzeń latentna dla różnych β](images/lab07_latent_by_beta.png)

Hipoteza potwierdzona: wraz z β spada KL, a rośnie błąd rekonstrukcji. Wynik pochodzi z jednego ziarna.

**Trening GAN (zadania 3.1 i 3.2).**

![Straty GAN i wyjście dyskryminatora](images/lab07_gan_diagnostics.png)
![Próbki z ustalonego szumu w kolejnych epokach](images/lab07_sample_evolution.png)

Od 8. epoki straty prawie się nie zmieniają (D ok. 1,25, G ok. 1,0), a D(x) i D(G(z)) wynoszą 0,51 i 0,39. Próbki w tym czasie nadal się zmieniają i zyskują szczegóły. Strata mierzy przewagę nad bieżącym przeciwnikiem, a nie jakość obrazu, dlatego oceniamy próbki z ustalonego szumu.

**Różnorodność (zadanie 3.4).**

| | Entropia klas | Średnia pewność klasyfikatora |
|---|---|---|
| GAN | 0,991 | 0,782 |
| prawdziwe obrazy | 0,999 | 0,918 |

![Rozkład klas](images/lab07_class_distribution.png)

Nie widać mode collapse między klasami: generator tworzy wszystkie 10, a najrzadsza (sandał) ma 6,7%. Niższa pewność oznacza, że część próbek jest niejednoznaczna. Entropia klas nie wykryłaby zapadnięcia wewnątrz jednej klasy.

**FID-lite (zadanie dodatkowe).** Mniej znaczy lepiej.

| Obrazy | Odległość Frécheta |
|---|---|
| prawdziwe (druga połowa testu) | 0,3 |
| DCGAN Keras, 30 epok | 12,6 |
| DCGAN PyTorch, 10 epok | 46,2 |
| niewytrenowany generator | 228,4 |

![FID-lite](images/lab07_fid_lite.png)

Kolejność jest zgodna z oczekiwaną. Epoka trwa w obu bibliotekach tyle samo (5,9 s), ale generatory trenowano przez różną liczbę epok i z innym wymiarem szumu, więc tabela nie porównuje bibliotek.
