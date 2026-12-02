# Gate di #43 — Kernel multithread deterministico

Stato: **PASS**.

- **Bit-identità.** In CI, sulla fixture, il Percorso additivo con 1, 2, 3, 4 e 8 thread dà gli
  stessi bit del Percorso congelato. In locale, sul Checkpoint reale, un prompt di 5.317 token e
  16 decode danno gli stessi bit con 1, 2, 4, 6, 8 e 12 thread: logits di ogni chiamata e KV
  pubblicata.
- **Prefill.** Il prefill di 5.317 token scende da 1.309 s (#41, un thread) a 699 s con il nuovo
  kernel a righe su un thread, e a **242,6 s con 8 thread**.

Checkpoint reale: `Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775`
(installato in #38, nessun nuovo download). Base: `main` a `1490be1`. Codice misurato: `b841089`.
Date: 1 e 2 dicembre 2026.

Gate **locale** per il Checkpoint reale: le misure vengono da un solo host e non si estendono ad
altre CPU, compilatori, librerie matematiche o numeri di thread. La CI ripete le attestazioni su
fixture.

## Che cosa è cambiato

- **Nuovo sorgente nativo** `native/inwime_rows.c`, con header versionato `inwime_rows.h`
  (`INWIME_ROWS_ABI_VERSION 1`), compilato nella libreria degli operatori con gli stessi flag
  (`-O3 -fno-fast-math -ffp-contract=off -fno-builtin`).
  - `inwime_rows_linear` ha il contratto e i byte dell'operatore `linear` di #41: stessi codici di
    stato, stessa frequenza di cancellazione, stessi byte in `y` anche dopo un overflow.
  - Cambia l'ordine di calcolo. Ogni passata su un segmento di riga calcola 8 posizioni, poi 4, poi
    1, su accumulatori indipendenti. Ogni accumulatore somma in ordine di colonna, senza FMA. I
    risultati sono scritti e controllati posizione per posizione, nell'ordine del riferimento.
  - Le somme FP64 di posizioni diverse si sovrappongono invece di aspettare una sola catena di
    dipendenze. Su un thread, forma gate/up del 0.5B con 32 posizioni: 21,2 ms contro 75,2 ms.
  - È un kernel a foglia secondo l'ADR 0002: niente allocazioni, I/O, thread o stato globale.
- **Partizione per righe in Python** (`inwime/parallel.py`, `RowParallel`). `threads - 1` worker
  più il thread chiamante. Ogni range scrive output disgiunti, senza riduzioni concorrenti:
  - `linear`: le righe di una tile, tagliate ai confini di riga;
  - `attention`: unità (head, intervallo di posizioni) di costo causale bilanciato, sul kernel di #41;
  - espansione BF16→FP64 del Gestore delle regioni: intervalli di elementi disgiunti, tramite un
    `math_backend` che la divide.

  Ogni elemento è calcolato dallo stesso kernel, dagli stessi input, nello stesso ordine di una
  chiamata su un thread.
  - Lo stato della chiamata è quello del primo range che fallisce.
  - Le eccezioni sono rilanciate solo dopo che tutti i range hanno finito.
  - Nessun range scrive ancora quando la chiamata ritorna, anche se il thread chiamante viene
    interrotto.
  - Le chiamate i cui output di posizioni diverse si sovrappongono (stride più corto delle righe)
    non vengono divise.
  - Le chiamate piccole restano sul thread chiamante: almeno 2^20 moltiplicazioni-addizioni per
    range, almeno 2^17 elementi per range di espansione.
- **Gate parallelo all'avvio** (`gate.check_parallel`). Prima di usare più thread, il Motore esegue
  `linear`, `attention` ed espansione divisi al massimo, sui casi del gate, e li confronta con una
  chiamata intera: lo stesso stato e, quando la chiamata riesce, gli stessi byte. Se fallisce, il
  Motore resta su un thread (rollback dell'ADR 0001) e il banner lo segnala. Il gate degli operatori
  controlla inoltre il kernel a righe con tre casi nuovi: blocchi di 13 e 19 posizioni, e un
  overflow a metà di un gruppo. Dove passa, il kernel a righe diventa il `linear` del Motore. Una
  libreria che ne è priva lascia il `linear` di #41 e dà un avviso; una che ne ha uno diverso fa
  fallire il gate.
- **Numero di thread configurabile.** Si imposta con `inwime serve --threads N`. Il default è il
  numero di CPU utilizzabili, al massimo 8, il valore migliore misurato qui sotto. Il numero di
  thread compare nel banner, nella diagnostica della computazione (`threads`) e in `inwime doctor`.
  Fa parte del Percorso computazionale, quindi della chiave di compatibilità della cache del
  prefisso, anche se non cambia alcun bit.
- **Budget dei buffer dichiarato.** Il parallelismo non ha arene proprie: i range leggono la tile
  dei pesi della sessione e scrivono le sue attivazioni, tutte nel piano di memoria. Su più thread
  la tile del Percorso additivo passa da 262.144 a 2^21 elementi: 16 MiB FP64 e 4 MiB di staging,
  +18.350.080 B di piano. Con tile da 262.144 i range erano troppo corti rispetto al costo di
  risveglio di un thread: misurato 30–45 µs per range, contro circa 1,1 ms di calcolo di una tile da
  32 posizioni su un thread. Su un thread la tile resta da 262.144. Il Percorso congelato non cambia.
  Gli stack dei thread sono quelli di default dell'interprete e sono compresi nell'RSS misurato.

## Attestazione 1 — Bit-identità a più thread (fixture, CI)

- **`tests_inwime/test_additive.py`.** Percorso additivo con `RowParallel` a 1, 2, 3, 4 e 8
  thread, contro il Percorso congelato. Confronta i logits di ogni posizione, ogni residual e
  l'intera KV dopo ogni chiamata.
  - Configurazioni: riferimento Python, operatori nativi, operatori nativi con il kernel a righe.
  - Tile da 262.144 e da 7 elementi (ogni riga tagliata).
  - Divisione spinta al massimo, fino a una riga, o a un'unità head e posizione, per range.
  - Testa tied contro la gemella duplicata.
  - I sei scenari di errore dell'ADR 0001 a 1 e 4 thread.
- **`tests_inwime/test_parallel.py`.** `linear`, `attention` ed espansione da 1 a 16 thread contro
  una chiamata.
  - Stati combinati (non finito, cancellato, invalido).
  - Nessun range ancora in esecuzione dopo un errore o un'eccezione.
  - Layout con righe sovrapposte.
  - Flag di cancellazione impostato mentre gli altri range sono dentro il kernel.
  - Test di race: 40 ripetizioni di `linear` e 20 di `attention` ed espansione a 12 thread.
- **`tests_inwime/test_gate.py`.** Il gate vede un kernel a righe che scrive oltre un overflow. Il
  gate parallelo vede un operatore che dà un ulp diverso fuori dal thread chiamante.

Sensibilità, verificata a mano su questo host: lo stesso sorgente compilato con
`-ffp-contract=fast -march=native` (FMA) fallisce il gate del kernel a righe al primo caso.

## Attestazione 2 — Bit-identità sul Checkpoint reale (locale)

`tools/rows43_bench.py`, un processo per configurazione. Lo stesso prompt (SHA256 in ogni file
`run-*.json`) passa per 1 prefill e 16 decode greedy. I digest SHA256 dei logits di ogni chiamata e
della KV pubblicata alla fine coincidono con quelli del run a un thread per **2, 4, 6, 8 e 12
thread**, a cache calda e fredda (`bits_equal_to_one_thread: true` in `summary`). Anche i token
greedy coincidono, a partire da `[1619, 16597, 6339, 11, 29058, …]`. Il run a un thread è la
computazione `c-fp64-ordered`: espansione con il kernel pinned, operatori bit-identici al
riferimento Python, quindi al Percorso congelato (#41).

## Misure — prefill e decode sul 0.5B

Prompt di 5.317 token (`docs/VISION_AND_ROADMAP.md` tokenizzato, ripetuto e tagliato, come in #41),
blocchi da 32 posizioni, poi 16 decode greedy.

| Thread | Cache | Prefill (s) | Prefill (token/s) | Decode (token/s) | Letti da storage nel prefill | RSS di picco |
|---|---|---|---|---|---|---|
| 1 | calda | 699,1 | 7,61 | 1,12 | 0 B | 490,7 MB |
| 2 | calda | 407,6 | 13,05 | 1,47 | 0 B | 509,4 MB |
| 4 | calda | 287,1 | 18,52 | 1,64 | 0 B | 509,4 MB |
| 6 | calda | 256,3 | 20,75 | 1,56 | 0 B | 509,1 MB |
| **8** | calda | **242,6** | **21,91** | 1,42 | 0 B | 508,9 MB |
| 12 | calda | 256,7 | 20,71 | 1,42 | 0 B | 509,1 MB |
| 8 | fredda | 241,8 | 21,99 | 0,79 | 988.069.888 B | 509,2 MB |

- Per confronto, #41 (un thread, kernel `linear` di #41): prefill di 1.309 s, 4,06 token/s.
- Le letture logiche di pesi sono le stesse in ogni run: 119,8 GB nel prefill e 988 MB per decode.
- Piano riservato per sessione: 289.137.715 B su più thread, 270.787.635 B su un thread.
- Oltre 8 thread il prefill rallenta: da qui il default.
- Il decode (una posizione per chiamata) è limitato da lettura ed espansione dei pesi più che dal
  calcolo, e migliora poco con i thread.
- L'espansione BF16→FP64 resta nel Gestore delle regioni, che il Percorso congelato non permette di
  modificare. Costa 37 s su 242 s a 8 thread e 49 s su 699 s a un thread: è limitata dalla banda di
  memoria e la divisione in range la accelera poco.

**Cache calda e fredda.**

- **Calda.** Le pagine sono quelle appena lette dal controllo SHA256 dell'avvio del Motore, cioè
  l'intero Checkpoint: 0 B letti da storage, misurati con `read_bytes` di `/proc/self/io`.
- **Fredda.** Prima di ogni chiamata il tool espelle i file del Checkpoint dalla page cache Linux
  (`posix_fadvise(DONTNEED)`, senza root e senza scrivere nulla):
  - prefill: 988.069.888 B letti da storage;
  - ogni decode: altri 988.069.888 B.

  Nel prefill a freddo solo la prima lettura di ogni peso viene dallo storage. I blocchi successivi
  trovano le pagine in cache, perché l'intero Checkpoint sta nella page cache, quindi il prefill
  freddo e quello caldo quasi coincidono. Il decode a freddo misura invece la lettura completa dei
  pesi a ogni token: 0,79 token/s, circa 1,3 s per token. La cache del VHDX lato Windows non è
  controllabile da WSL: «fredda» vale per la page cache Linux, non per l'host.

**Stato termico e di alimentazione.** Ogni run registra lo stato dell'host Windows via PowerShell,
prima, subito dopo il prefill e alla fine.

- Alimentazione: rete elettrica collegata in tutti i run, batteria al 52%, schema «Bilanciato»
  (`381b4222-f694-41f0-9685-ff5bb260df2e`).
- Prestazioni del processore: 62–98% del nominale, 41–76% della frequenza massima, a campioni
  istantanei (dettagli in `host` di ogni JSON).
- Temperatura: **NON MISURATA**. `MSAcpi_ThermalZoneTemperature` restituisce «Accesso negato» senza
  privilegi di amministratore.
- Carico: prima di ogni run il tool aspetta un load average a 1 minuto sotto 1,5, ma l'host aveva
  già un carico di fondo di circa 1,4 da altri processi. I tempi sono indicativi, non un benchmark.
- Ordine dei run: 8, 12, 6, 4, 2 thread a caldo, 8 a freddo, 1 a caldo, uno dopo l'altro.
- Memoria prima dei run: `free-before.txt`, `uptime-before.txt`. La VM aveva già circa 2 GB di swap
  in uso da altri processi.

**Rispetto al timeout dell'harness.** Il prefill di 5.317 token a 8 thread (242,6 s) sta sotto i
300 s dopo cui DeepSeek Harness abbandona la richiesta. Il margine è di circa 57 s su questo host,
in queste condizioni. La verifica con l'harness reale è del gate E2E, non di questo ticket.

## ADR 0002: pool di thread nativo?

L'ADR 0002 rinvia un pool nativo a «se le misure di #43 mostrano un costo di distribuzione del lavoro
eccessivo». Misurato:

- risvegliare un thread Python costa 30–45 µs per range;
- con tile da 262.144 elementi la distribuzione dominava: 8 thread erano appena 1,4× più veloci di
  uno su 256 token;
- con tile da 2^21 elementi la distribuzione torna piccola rispetto al calcolo: 2,9× a 8 thread sul
  prompt lungo. Il limite residuo è l'espansione nel Gestore delle regioni, non la distribuzione.

Il pool nativo **non** è giustificato da queste misure. Resta una capacità separata, da riaprire se
un modello con tile più corte o un altro host mostrano il contrario.

## Regressione M7–M10

Suite storica `tests/` al commit `b841089`: **1260 passed**, incluso il gate H (`src/` e
`inwime_runtime/` invariati), con `--basetemp` su disco fisico fuori dal repository come in #41.
Suite del prodotto
`tests_inwime/`: 548 passed, 2 skipped (librerie pacchettizzate assenti nel checkout di sorgente; la
CI le esegue).

## Configurazione certificata

- CPU: 12th Gen Intel Core i7-12700H, 20 CPU logiche (6 P-core con HT, 8 E-core); WSL2, kernel
  `6.18.58.1-microsoft-standard-WSL2`.
- Compilatore: GCC 15.2.0 (Ubuntu 15.2.0-16ubuntu1); glibc 2.43 (Ubuntu 2.43-2ubuntu2.7).
- Python 3.14.4; flag di `make ops-kernel` e `make cpu-kernel`.
- Thread certificati sul Checkpoint reale: 1, 2, 4, 6, 8, 12. Sulla fixture: 1, 2, 3, 4, 8, più
  16 per gli operatori.
- La garanzia non si estende ad altre CPU, compilatori, librerie matematiche o numeri di thread non
  verificati. Su ogni host il gate parallelo all'avvio ricontrolla il numero di thread scelto.

## Limiti

- L'attention usa il kernel di #41, una catena di somme per score, divisa tra thread ma non
  riscritta. A 5.317 token di contesto è una parte importante del prefill.
- Il decode resta sotto 2 token/s: lettura ed espansione dell'intero Checkpoint a ogni token.
- Dopo un errore una chiamata divisa restituisce lo stato di una chiamata intera, ma non i suoi
  byte, perché gli altri range proseguono. Il runtime non pubblica nulla dopo un errore (#42).
- Il gate parallelo all'avvio usa i casi del gate degli operatori, non il Checkpoint. La
  bit-identità sul Checkpoint reale è l'attestazione 2, solo per questo host.

## Riproduzione

    make cpu-kernel ops-kernel
    PYTHONPATH=. .venv-product/bin/pytest -q tests_inwime
    for cfg in "8 warm" "12 warm" "6 warm" "4 warm" "2 warm" "8 cold" "1 warm"; do set -- $cfg
      PYTHONPATH=. INWIME_CPU_KERNEL=build/libinwime_cpu.so INWIME_OPS_KERNEL=build/libinwime_ops.so \
          .venv-product/bin/python -m tools.rows43_bench run --threads $1 --cache $2 --tokens 5317 \
          --decode 16 --output results/issue43/run-t$1-$2.json
    done
    .venv-product/bin/python -m tools.rows43_bench summary results/issue43/run-*.json
