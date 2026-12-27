# Odpowiedzi na pytania kontrolne

Numeracja jak w notebookach. Tam, gdzie to możliwe, odpowiedź odwołuje się do wyniku z odpowiedniego zadania.

- [Lab 01](#lab-01-tensory-i-spadek-gradientu)
- [Lab 02](#lab-02-perceptron-i-mlp)
- [Lab 03](#lab-03-trening-sieci-w-keras)
- [Lab 04](#lab-04-cnn-i-transfer-learning)
- [Lab 05](#lab-05-dane-tabelaryczne-w-pytorch)
- [Lab 06](#lab-06-redukcja-wymiarowości-i-autoenkodery)
- [Lab 07](#lab-07-vae-i-gan)

## Lab 01: tensory i spadek gradientu

**1. Czym różni się `tf.constant` od `tf.Variable`? Jaki jest odpowiednik zmiennej w PyTorch?**
`tf.constant` jest niezmienny. `tf.Variable` przechowuje stan, który można zmieniać w miejscu (`assign`), i jest domyślnie śledzony przez `GradientTape`. W PyTorch odpowiada mu tensor z `requires_grad=True`, a w modelach `nn.Parameter`.

**2. `y_pred` ma kształt `(64, 1)`, a `y` `(64,)`. Jaki kształt ma `y_pred - y`?**
`(64, 64)`. Broadcasting traktuje `y` jak `(1, 64)` i odejmuje każdą etykietę od każdej predykcji. MSE policzy się bez błędu, ale dla 4096 niepasujących par, więc model uczy się przewidywać średnią. Dlatego funkcja `mse` w Labie 01 zgłasza wyjątek przy różnych kształtach.

**3. Po co `optimizer.zero_grad()`?**
PyTorch dodaje nowe gradienty do `.grad`, zamiast je zastępować. Bez zerowania krok korzysta z sumy gradientów ze wszystkich poprzednich batchy. W zadaniu 2 ten sam gradient 6 narasta do 6, 12, 18.

**4. Dlaczego autograd używa trybu odwrotnego, a nie różnic skończonych?**
Strata jest jedną liczbą, a parametrów są miliony. Tryb odwrotny daje cały gradient w jednym przejściu wstecz, kosztem kilku przejść w przód. Różnice skończone wymagają co najmniej jednego dodatkowego przejścia na każdy parametr i są niedokładne: duże `h` daje błąd obcięcia, a małe błąd zaokrągleń. Nadają się do sprawdzania gradientu.

**5. Co się dzieje z GD przy zbyt dużym learning rate? Jak wyznaczyć próg?**
Kolejne kroki przeskakują minimum coraz dalej i strata rośnie. Dla straty kwadratowej błąd wzdłuż wektora własnego hesjanu mnoży się w każdym kroku przez `1 - lr·λ`, więc zbieżność wymaga `lr < 2/λ_max`. W zadaniu 4.1 próg wynosi 0,494: przy 0,98 progu strata maleje, a przy 1,05 rośnie.

**6. Po dwa przykłady parametrów i hiperparametrów.**
Parametry: wagi `w` i bias `b` regresji, współczynniki wielomianu. Hiperparametry: learning rate, rozmiar batcha, stopień wielomianu, siła regularyzacji λ.

**7. Zalety i wady mini-batch SGD wobec full-batch GD.**
Zalety: wiele aktualizacji w jednej epoce, małe zużycie pamięci, szum pomagający opuszczać płaskie obszary i punkty siodłowe. Wady: zaszumiony gradient, wahania wokół minimum i niższy próg stabilności. W zadaniu 5.1 przy `lr = 0.05` batche 16 i 64 rozbiegły się, a full-batch nie.

**8. Dlaczego stopnia wielomianu nie wybieramy na zbiorze treningowym?**
Błąd treningowy maleje z każdym stopniem, więc zawsze wygrałby największy model. Zbiór walidacyjny służy do wyboru hiperparametrów, a testowy do jednorazowej oceny gotowego modelu. W zadaniu 6.1 walidacja wybiera stopień 3, choć stopień 15 ma najniższy błąd treningowy.

## Lab 02: perceptron i MLP

**1. Reguła uczenia perceptronu. Czym różni się od spadku gradientu? Kiedy jest zbieżna?**
`w ← w + η(y - ŷ)x`, `b ← b + η(y - ŷ)`, gdzie `ŷ` to wynik funkcji progowej. Funkcja progowa ma pochodną równą zero prawie wszędzie, więc nie jest to spadek gradientu straty 0/1. Wagi zmieniają się tylko po błędzie. Zbieżność w skończonej liczbie kroków jest gwarantowana, gdy klasy są liniowo separowalne.

**2. Dlaczego perceptron nie rozwiąże XOR, a MLP tak?**
Perceptron wyznacza jedną prostą, a klasy XOR leżą na przeciwnych przekątnych kwadratu. Warstwa ukryta przekształca punkty do przestrzeni, w której są liniowo separowalne: dwa neurony mogą wyznaczyć dwie proste, a wyjście je łączy.

**3. Dlaczego sieć bez nieliniowości jest modelem liniowym?**
Złożenie przekształceń afinicznych jest afiniczne: `W2(W1x + b1) + b2 = (W2W1)x + (W2b1 + b2)`. Dodatkowe warstwy nie zwiększają więc klasy funkcji.

**4. Znikający gradient. Dlaczego sigmoid jest bardziej podatny niż ReLU?**
Gradient pierwszych warstw jest iloczynem pochodnych wszystkich kolejnych. Pochodna sigmoidu wynosi najwyżej 0,25, więc iloczyn maleje wykładniczo z głębokością. Pochodna ReLU dla aktywnych neuronów wynosi 1. W zadaniu 2.2 stosunek normy gradientu pierwszej warstwy do ostatniej to ok. 10⁻¹³ dla sigmoidu i ok. 1,4 dla ReLU.

**5. Ile parametrów ma MLP 10 → 32 → 16 → 3?**
`(10+1)·32 + (32+1)·16 + (16+1)·3 = 352 + 528 + 51 = 931`.

**6. Dlaczego gradient sigmoidu z BCE upraszcza się do `ŷ - y`? Co daje `BCEWithLogitsLoss`?**
`∂L/∂ŷ = (ŷ - y) / (ŷ(1 - ŷ))`, a `∂ŷ/∂z = ŷ(1 - ŷ)`. Czynniki `ŷ(1 - ŷ)` się skracają, więc gradient nie zanika przy pewnej, ale błędnej predykcji. `BCEWithLogitsLoss` liczy stratę bezpośrednio z logitów stabilnym wzorem (log-sum-exp), dzięki czemu nie pojawia się `log(0)`.

**7. Sequential a Functional API.**
Sequential to liniowy stos warstw z jednym wejściem i wyjściem. Functional API opisuje dowolny graf bez cykli. W Sequential nie zbudujemy np. połączenia rezydualnego, sieci z dwoma wejściami ani enkodera VAE z trzema wyjściami.

**8. Kroki pętli PyTorch. Co robią `train()`, `eval()` i `no_grad()`?**
Pobranie batcha i przeniesienie na urządzenie, `zero_grad()`, przejście w przód, strata, `backward()`, `step()`. `train()` i `eval()` przełączają zachowanie warstw takich jak Dropout i BatchNorm. `no_grad()` wyłącza budowę grafu, co oszczędza pamięć i czas, ale nie zmienia trybu warstw. Przy ewaluacji potrzebne są więc oba.

## Lab 03: trening sieci w Keras

**1. Dlaczego softmax w klasyfikacji, a wyjście liniowe w regresji?**
Softmax zwraca rozkład prawdopodobieństwa po 10 klasach. W regresji cel może przyjąć dowolną wartość, więc wyjście nie powinno być ograniczone. Sigmoida zwracałaby tylko wartości od 0 do 1, a ceny sięgają 5,0, więc większości z nich sieć nie mogłaby przewidzieć.

**2. `sparse_categorical_crossentropy` a `categorical_crossentropy`.**
Liczą tę samą stratę. Pierwsza przyjmuje etykiety jako liczby całkowite, druga jako wektory one-hot. Drugiej używamy też przy etykietach miękkich, np. po label smoothing lub mixup.

**3. Dlaczego `StandardScaler` dopasowujemy tylko na zbiorze treningowym?**
Średnia i odchylenie z całych danych zawierają informację o zbiorze testowym. To wyciek danych (*data leakage*): ocena przestaje być uczciwa i bywa zawyżona. W Labie 05 dla skalera efekt był zerowy, ale przy selekcji cech dokładność na czystym szumie wzrosła z 0,47 do 0,90.

**4. Ile parametrów ma `Dense(64)` po wejściu 8? A `BatchNormalization`?**
`Dense`: `(8 + 1)·64 = 576`. `BatchNormalization`: `4·64 = 256`, z czego 128 (γ i β) jest uczonych gradientowo, a 128 to średnie kroczące średniej i wariancji.

**5. Co robi `restore_best_weights=True`?**
Po zatrzymaniu przywraca wagi z epoki o najlepszej monitorowanej metryce. Bez tego zostają wagi z ostatniej epoki, czyli o `patience` epok późniejsze i zwykle bardziej przeuczone.

**6. Czym Adam różni się od SGD? Dlaczego SGD bez momentum uczy się wolniej?**
Adam łączy średnią kroczącą gradientu (momentum) z dzieleniem kroku przez pierwiastek średniej kroczącej kwadratu gradientu, osobno dla każdej wagi. SGD używa jednego kroku dla wszystkich wag i tylko bieżącego gradientu, więc wolno porusza się w kierunkach o małej krzywiźnie. W zadaniu 4.1 po 10 epokach SGD miał najniższą dokładność walidacyjną ze wszystkich czterech optymalizatorów.

**7. Strata walidacyjna rośnie od 8. epoki, a treningowa spada.**
To przeuczenie. Trzy działania: early stopping z przywróceniem najlepszych wag, regularyzacja (Dropout, L2) albo mniejszy model, więcej danych lub augmentacja.

**8. Jak działa Dropout w treningu i w predykcji?**
W treningu każda aktywacja jest zerowana z prawdopodobieństwem `p`, a pozostałe są mnożone przez `1/(1-p)`. W predykcji Dropout nic nie robi. Skalowanie sprawia, że wartość oczekiwana aktywacji jest taka sama w obu trybach.

## Lab 04: CNN i transfer learning

**1. Wejście 64x64x3, `Conv2D(20, kernel_size=5, strides=1, padding="valid")`.**
Kształt: `64 - 5 + 1 = 60`, czyli `60x60x20`. Parametry: `5·5·3·20 + 20 = 1520`.

**2. Dlaczego warstwa splotowa ma mniej parametrów niż gęsta?**
Lokalna łączność: neuron widzi tylko małe okno. Współdzielenie wag: ten sam filtr działa w każdym miejscu obrazu, więc liczba parametrów nie zależy od jego rozmiaru. Dla obrazu 32x32x3 `Conv2D(32, 3)` ma 896 parametrów, a `Dense(32)` 98 336.

**3. `MaxPooling2D(2)` a `GlobalAveragePooling2D`.**
`MaxPooling2D(2)` wybiera maksimum z okien 2x2 i zmniejsza oba wymiary o połowę. `GlobalAveragePooling2D` uśrednia całą mapę do jednej liczby na kanał. Obie warstwy mają 0 parametrów.

**4. Dlaczego augmentacja nie działa w `evaluate` i `predict`? Przykłady błędnej augmentacji.**
Warstwy augmentacji przekształcają obraz tylko przy `training=True`, a obie metody wywołują model z `training=False`; ocena ma być powtarzalna i dotyczyć prawdziwych obrazów. Dla CIFAR-10 błędne byłoby odbicie w pionie (samochód do góry kołami nie występuje w danych). Dla MNIST błędne są obrót o 180° (6 staje się 9) i odbicie w poziomie.

**5. Blok rezydualny.**
`y = ReLU(F(x) + x)`. Pochodna skrótu wynosi 1, więc gradient dociera do wczesnych warstw bez zanikania, a blok łatwo może nauczyć się identyczności (`F(x) = 0`). Splot 1x1 w skrócie jest potrzebny, gdy zmienia się liczba kanałów lub rozdzielczość (`stride > 1`).

**6. Dwa etapy transfer learningu.**
Najpierw ekstrakcja cech: baza jest zamrożona i uczy się tylko nowa głowa. Potem fine-tuning: odmrażamy górne warstwy bazy i trenujemy z bardzo małym learning rate, aby nie zniszczyć cech z ImageNet. Głowę trenujemy najpierw, bo losowe wagi dają duże, przypadkowe gradienty, które zepsułyby bazę.

**7. Obrazy podzielone przez 255, a potem `mobilenet_v2.preprocess_input`.**
Funkcja oczekuje wartości 0–255 i liczy `x/127.5 - 1`. Dla danych z zakresu 0–1 wynik mieści się w przedziale od -1 do -0,992, więc sieć widzi prawie jednolicie czarne obrazy i dokładność mocno spada. Program nie zgłosi przy tym błędu.

**8. Po co `baza(x, training=False)`?**
`trainable` decyduje, czy wagi są aktualizowane, a `training`, w jakim trybie działają warstwy. Z `training=False` BatchNorm używa statystyk z ImageNet także po odmrożeniu bazy. Inaczej liczyłby je z małych batchy nowego zbioru i nadpisał średnie kroczące.

## Lab 05: dane tabelaryczne w PyTorch

**1. Dlaczego `BCEWithLogitsLoss` zamiast `Sigmoid` + `BCELoss`?**
Łączy obie operacje w stabilny numerycznie wzór. Ostatnia warstwa zwraca logit, czyli dowolną liczbę rzeczywistą; prawdopodobieństwo daje dopiero `torch.sigmoid`.

**2. `best_state = model.state_dict()` bez `deepcopy`.**
`state_dict()` zwraca referencje do tensorów, które optymalizator zmienia w miejscu. „Najlepsze” wagi byłyby więc zawsze wagami z ostatniej epoki.

**3. Dlaczego próg wybieramy na walidacji? Czy zmienia ROC-AUC?**
Próg jest hiperparametrem, a wybór na teście zawyżyłby wynik. ROC-AUC się nie zmienia, bo zależy tylko od kolejności predykcji, a nie od progu.

**4. Czy ROC-AUC = 0,95 oznacza dobrą kalibrację?**
Nie. AUC mierzy ranking: podzielenie wszystkich prawdopodobieństw przez 10 nie zmieni AUC, ale zepsuje kalibrację. Sprawdzamy ją krzywą kalibracji i Brier score. W zadaniu 3.2 las losowy ma AUC 0,997, a najgorszy Brier score (0,031).

**5. Trzy wycieki, których nie usunie `Pipeline`.**
Próbki tej samej osoby lub duplikaty w obu częściach podziału, cecha powstała po ustaleniu celu (np. skierowanie po diagnozie) oraz wielokrotne używanie zbioru testowego do wyboru modelu. Czwarty przykład to losowy podział szeregu czasowego.

**6. Dlaczego selekcja cech na szumie dała 0,9? Jak wykryć tę wadę?**
Spośród 5000 losowych cech wybrano te, które przypadkiem korelują z etykietami, także z etykietami foldów testowych. Wadę wykrywa test permutacyjny: po wymieszaniu etykiet poprawna procedura powinna dać ok. 0,5. Pomaga też ocena na całkiem odłożonych danych.

**7. Dlaczego naiwny przedział z CV jest zbyt wąski?**
Zbiory treningowe foldów w dużej części się pokrywają, więc wyniki są skorelowane, a wzór `s²/J` zakłada niezależność. Poprawka Nadeau-Bengio zastępuje `1/J` przez `1/J + n_test/n_train`. W zadaniu 6.1 przedział AUC dla MLP rozszerza się z [0,985; 1,003] do [0,981; 1,008].

**8. Dlaczego `mean radius` wychodzi prawie nieistotna?**
Jest silnie skorelowana m.in. z `mean perimeter`, `mean area` i `worst radius`. Po jej permutacji model korzysta z pozostałych, więc AUC prawie nie spada. Mała ważność oznacza, że cecha jest zastępowalna, a nie że nie ma znaczenia klinicznego. Można permutować całe grupy skorelowanych cech.

## Lab 06: redukcja wymiarowości i autoenkodery

**1. Dlaczego LDA daje najwyżej `C - 1` wymiarów?**
Macierz rozrzutu międzyklasowego powstaje z `C` średnich klas powiązanych średnią ogólną, więc ma rząd co najwyżej `C - 1`. LDA używa etykiet i maksymalizuje stosunek rozrzutu międzyklasowego do wewnątrzklasowego. PCA nie zna etykiet i maksymalizuje wariancję.

**2. Co oznacza `explained_variance_ratio_` w PCA i w LDA?**
W PCA to udział składowej w całkowitej wariancji danych. W LDA to udział osi w wariancji międzyklasowej, dlatego 9 składowych sumuje się do 1, choć nie opisują całych danych.

**3. Kiedy wolimy TruncatedSVD?**
Dla dużych macierzy rzadkich, np. TF-IDF. SVD nie centruje danych, więc zachowuje zera. Centrowanie w PCA zamieniłoby macierz na gęstą.

**4. Kiedy autoenkoder rozpina tę samą podprzestrzeń co PCA?**
Gdy jest liniowy, ma jedną warstwę ukrytą i stratę MSE, dane są centrowane (lub warstwy mają bias), a trening doszedł do optimum. Wagi nie muszą być składowymi głównymi: mogą być dowolną, nieortogonalną bazą tej podprzestrzeni. W zadaniu 6.1 największy kąt między podprzestrzeniami zmalał z 87,9° do 2,7°.

**5. Dlaczego autoenkoder odszumiający uczy się cech przy dużym latencie?**
Wejście różni się od celu, więc skopiowanie wejścia nie minimalizuje straty. Sieć musi wykorzystać strukturę danych, aby oddzielić sygnał od szumu, i to zadanie zastępuje wąskie gardło.

**6. Dlaczego silhouette nie służy do porównywania przestrzeni? Czym różnią się ARI i NMI?**
Silhouette zależy od odległości, a te mają inną skalę i rozkład w każdym wymiarze. ARI i NMI porównują podział na skupienia z prawdziwymi etykietami, więc nie zależą od przestrzeni. W zadaniu 7.1 najwyższe silhouette ma AE 2 (0,40), a jego ARI jest najniższe (0,23).

**7. `Conv2DTranspose(16, kernel_size=4, strides=2, padding="valid")` dla wejścia 7x7.**
`(7 - 1)·2 + 4 = 16`, czyli `16x16x16`.

**8. Jak wybrać próg w detekcji anomalii bez wycieku? Kiedy metoda zawodzi?**
Jako percentyl błędu na odłożonych danych normalnych, bez użycia anomalii i zbioru testowego. Metoda zawodzi dla klas prostych, które model odtwarza dobrze mimo braku w treningu. Przykład to cyfra 1: AUC 0,30, czyli gorzej niż losowo.

## Lab 07: VAE i GAN

**1. Składniki straty VAE i skutki ich usunięcia.**
Rekonstrukcja i dywergencja KL do `N(0, I)`. Bez KL model staje się zwykłym autoenkoderem: wariancje maleją do zera, w latencie powstają dziury i losowe próbki są złe. Bez rekonstrukcji enkoder zwraca `N(0, I)` dla każdego obrazu, a dekoder nie uczy się niczego.

**2. Trik reparametryzacji.**
Zamiast losować `z ~ N(μ, σ²)`, liczymy `z = μ + σ·ε`, gdzie `ε ~ N(0, I)`. Losowość jest poza ścieżką obliczeń, więc gradient przechodzi przez `μ` i `σ` do enkodera. Przez samo losowanie nie da się propagować gradientu.

**3. Dlaczego enkoder zwraca `log σ²`?**
Wartość może być dowolną liczbą rzeczywistą, a `σ = exp(0.5·log σ²)` zawsze jest dodatnia, bez dodatkowych ograniczeń. Logarytm jest też stabilny numerycznie i występuje wprost we wzorze na KL.

**4. Dlaczego próbki VAE są rozmyte?**
Strata rekonstrukcji liczona dla każdego piksela osobno nagradza średnią z możliwych obrazów, a średnia ostrych obrazów jest rozmyta. GAN nie porównuje pikseli: dyskryminator odrzuca obrazy rozmyte, bo łatwo je odróżnić od prawdziwych.

**5. Funkcja celu GAN i strata non-saturating.**
`min_G max_D E[log D(x)] + E[log(1 - D(G(z)))]`. Na początku treningu `D(G(z)) ≈ 0`, więc `log(1 - D(G(z)))` ma prawie zerowy gradient względem logitu. Dlatego generator maksymalizuje `log D(G(z))`: punkt równowagi jest ten sam, a gradient duży właśnie wtedy, gdy generator jest słaby.

**6. `fake.detach()` w PyTorch a wybór wag w Keras.**
W obu przypadkach krok dyskryminatora nie może zmieniać generatora. `detach()` odcina graf, więc `backward()` nie liczy gradientów G i nie zwalnia grafu potrzebnego w kroku G. W Keras `tape.gradient(d_loss, discriminator.trainable_weights)` liczy gradient tylko względem wag D, więc odcinanie nie jest potrzebne.

**7. Mode collapse: czym jest i jak go wykryć?**
Generator tworzy tylko kilka rodzajów obrazów, które oszukują dyskryminator. Mierzymy go np. entropią klas przypisanych próbkom przez klasyfikator (w zadaniu 3.4: 0,991, czyli prawie równy rozkład). Ta miara nie wykryje jednak zapadnięcia wewnątrz klasy, np. jednego wzoru koszuli, i zależy od błędów klasyfikatora.

**8. Dlaczego straty G i D nie mierzą jakości?**
Każda strata jest liczona względem bieżącego przeciwnika, który też się zmienia. Stała strata może więc towarzyszyć coraz lepszym obrazom. Zamiast niej stosujemy próbki z ustalonego szumu, FID, Inception Score i miary różnorodności. W zadaniu dodatkowym odległość Frécheta wynosi 0,3 dla prawdziwych obrazów, 12,6 dla GAN i 228 dla niewytrenowanego generatora.
