# Gate di #42 — Percorso additivo B: KV append-only e piano di capacità

Stato: **PASS**. I sei scenari di rollback sono bit-identici al prefill da zero sulla fixture, in
CI. Sul Checkpoint reale, in locale, lo sono divergenza, cancellazione durante un'estensione e riuso
successivo; troncamento esplicito, errore I/O ed errore computazionale non sono stati ripetuti sul
Checkpoint reale. Il piano di capacità è calcolato sull'host reale e rispettato sotto un cgroup. La
crescita di KV e attivazioni è misurata separatamente.
Checkpoint reale: `Qwen/Qwen2.5-0.5B-Instruct@7ae557604adf67be50417f59c2c2f167def9a775`
(installato in #38, nessun nuovo download). Base: `main` a `de6fb34`. Data: 28 novembre 2026.

Gate **locale** per il Checkpoint reale: le misure vengono da un solo host e non si estendono ad
altre CPU, compilatori, librerie matematiche o numeri di thread. La CI ripete le attestazioni su
fixture.

## Che cosa è cambiato

- `inwime/additive.py`: la KV ha un solo banco, senza copia e senza secondo banco (già da #41). Ogni
  posizione registra anche il proprio token, in un'arena di `capacity` interi contabilizzata nei
  metadati del piano. Le operazioni nuove:
  - `truncate(n)` pubblica una lunghezza più corta. Le righe oltre `n` sono invalidate e il loro
    contenuto non è dichiarato conservato.
  - `extend_to(tokens)` porta la sessione a una sequenza di token. Tiene il prefisso pubblicato più
    lungo, escluso l'ultimo token, di cui servono i logits. Se il prefisso diverge, pubblica il
    troncamento **prima** di scrivere (strategia 2 dell'ADR 0001), poi calcola solo il resto, come
    estensione pura.
  - Errori e cancellazioni non fermano più la sessione (non è più fail-stop). Lo stato visibile resta
    l'ultimo pubblicato: il troncamento, se è stato pubblicato. La chiamata successiva riusa quello
    stato e sovrascrive le righe scritte oltre la lunghezza pubblicata. Decisione del proprietario del
    28 novembre 2026, necessaria allo scenario «riuso successivo» e a #47.
- `inwime/capacity.py`: il piano di capacità. La capacità è il massimo numero di token il cui piano di
  sessione sta nel budget. Il piano di sessione è quello che il runtime riserva davvero sul Percorso
  computazionale attivo: KV, attivazioni, accumulatori, workspace, metadati, output, tile di pesi e
  staging. A questo si aggiunge la memoria trattenuta dalla cache del prefisso (`cache`, 0 fino a
  #47). Il budget è la memoria applicativa disponibile (`MemAvailable` limitata dallo spazio libero
  sotto ogni limite cgroup v2, `probe.memory`) meno una riserva per le allocazioni Python transitorie
  (default 256 MiB). La capacità non supera il contesto del Checkpoint né il limite superiore. Senza
  un budget misurabile non c'è piano, quindi non c'è capacità.
- `inwime/evidence.py`: limiti superiori configurabili dei Checkpoint certificati, alla Revisione
  certificata: 16.384 token per il 0.5B, 8.192 per il 7B.
- `inwime/engine.py`, `inwime/server.py`, `inwime/cli.py`: il Motore fa il piano una volta, a fine
  caricamento, e lo stampa all'avvio. Le opzioni sono `--max-context` e `--memory-reserve-mib`. Un
  piano non fattibile impedisce l'avvio (codice 13). Una richiesta oltre la capacità riceve 400
  `context_length_exceeded` prima di entrare in coda.

## Attestazione 1 — Sei scenari, bit-identità con il prefill da zero (fixture, CI)

`tests_inwime/test_additive.py`, fixture M10 non tied, riferimento Python e kernel nativi. Il
riferimento di ogni caso è una sessione nuova che fa il prefill dei token finali dalla posizione 0
in una chiamata: si confrontano i byte dei logits dell'ultima posizione e dell'intera KV pubblicata.

- **Estensione esatta, divergenza, prefisso della sessione:** `extend_to` calcola solo le posizioni
  oltre il prefisso comune; la traccia lo verifica (posizioni 6–7, poi 3–6, poi solo la 4).
- **Troncamento esplicito:** lunghezza e token pubblicati dopo `truncate(2)`; estensione successiva
  bit-identica; rifiuto oltre la lunghezza pubblicata o con un risultato ancora aperto.
- **Cancellazione (evento del runtime e flag letto solo dai kernel), errore I/O (backend dei file che
  fallisce una lettura), errore computazionale (operatore che segnala un output non finito)**, ognuno
  durante un'estensione esatta e dopo il troncamento di un prefisso divergente. Il guasto arriva nel
  secondo blocco, dopo che il primo ha già scritto righe KV oltre la lunghezza pubblicata. Stato
  visibile: l'ultimo pubblicato, cioè il troncamento quando il prefisso divergeva. Poi il **riuso
  successivo** riparte dal prefisso pubblicato ed è bit-identico.

## Attestazione 2 — Divergenza e riuso dopo cancellazione sul Checkpoint reale (locale)

`reuse.json`, configurazione servita (blocchi da 32, operatori nativi scelti dal gate):

| Caso | Logits finali e KV |
|---|---|
| A (96 token) da sessione vuota | identici al prefill da zero |
| B (96 token, diverge da A dopo 60) dopo A | identici; troncamento a 60, calcolate 36 posizioni in 7,2 s |
| B esteso di 64 token, cancellato nel secondo blocco, poi ripreso | stato visibile dopo la cancellazione: 96 token di B; ripresa identica |

Pesi letti dalla sessione in tutto il run: 6.573.459.456 B; letture da dispositivo: 0 B (cache calda).

## Attestazione 3 — Piano di capacità sull'host reale

| Run | Capacità | Limite | Budget | Piano di sessione | KV |
|---|---|---|---|---|---|
| `plan.json`, senza limite cgroup | 16.384 | `upper_limit` | 6.892.322.816 B | 814.054.795 B | 805.306.368 B |
| `plan-cgroup-1g.json`, `MemoryMax=1G`, swap 0 | 12.277 | `memory` | 612.159.488 B | 612.154.675 B | 603.439.104 B |

Sotto il cgroup lo spazio libero misurato a fine caricamento era 880.594.944 B. Il limite include la
cache delle pagine che il cgroup ha in carico dopo la verifica SHA256 dei pesi. La sessione alla
capacità pianificata (`memory-cgroup-1g-c12277-p64.json`) è stata costruita ed eseguita sotto lo
stesso limite, con un prompt di 64 token: RSS di picco 807.584 kB, nessun OOM.

I due piani confermano i valori dell'ADR 0001 per byte di KV per token: 49.152 B per il 0.5B. I
test del piano (`tests_inwime/test_capacity.py`) verificano anche il 7B con la geometria della sua
configurazione: 229.376 B per token, cioè 1,88 GB a 8.192 token. Sotto un cgroup da 2 GiB il 7B non
arriva a 8.192 token e il limite diventa `memory`: il piano non lo assume fattibile.

## Attestazione 4 — Crescita di KV e attivazioni, misurate separatamente

In CI (`test_kv_and_activation_growth_are_measured_separately`, tracemalloc sulla fixture):

- **KV:** una sessione da 64 posizioni alloca, rispetto a una da 8, le righe KV e il token di 56
  posizioni in più. Si confronta con il valore atteso dalla geometria, non con il piano.
- **Attivazioni:** la memoria allocata da un prefill di 60 token supera quella di uno di 4 solo per la
  copia dei token come argomenti, meno di 64 B per posizione. Una riga di attivazioni vale 640 B.

Il test fallisce con un secondo banco KV o con un buffer proporzionale al prompt: i due mutanti sono
stati provati in locale e scartati.

In locale (RSS da `/proc/self/status`, picco azzerato con `/proc/self/clear_refs` dopo la
costruzione della sessione; misure in kB, risoluzione di una pagina):

| Run | RSS aggiunta dalla sessione | Piano di sessione | Picco aggiunto dal prefill | Pesi letti dal prefill | Letture da dispositivo | Prefill |
|---|---|---|---|---|---|---|
| capacità 1.024, prompt 64 | 56.045.568 B | 58.957.195 B | 0 B | 1.703.974.656 B | 0 B | 13,2 s |
| capacità 16.384, prompt 64 | 811.151.360 B | 814.054.795 B | 0 B | 1.703.974.656 B | 0 B | 12,7 s |
| capacità 16.384, prompt 512 | 811.151.360 B | 814.054.795 B | 4.096 B | 11.725.899.520 B | 0 B | 99,2 s |
| cgroup 1 GiB, capacità 12.277, prompt 64 | 609.251.328 B | 612.154.675 B | 0 B | 1.703.974.656 B | 0 B | 12,8 s |

«Pesi letti» sono i byte letti dal Gestore delle regioni (`inference_read_bytes`): ogni blocco di 32
posizioni rilegge tutti i pesi, la testa solo per l'ultima posizione. «Letture da dispositivo» è
`read_bytes` di `/proc/self/io` durante il prefill: 0, perché la cache delle pagine serviva tutto.

Tra capacità 1.024 e 16.384 la RSS della sessione cresce di 755.105.792 B. La KV e i token del piano
crescono di 755.097.600 B. La differenza è di 8 KiB, sotto la risoluzione delle pagine. A capacità
fissa, il prompt passa da 64 a 512 token e il picco del prefill cresce di una pagina. Tutte le
arene, attivazioni comprese, sono allocate e azzerate alla costruzione della sessione. La RSS
aggiunta resta poco sotto il piano: una parte delle arene riusa memoria liberata dalla sessione di
caricamento.

**Cache calda, un thread.** I tempi di prefill sono indicativi, non un benchmark. Il Checkpoint era
già in cache. Temperatura e alimentazione **non misurate**. Memoria e carico prima dei run:
`free-before.txt`, `uptime-before.txt`. La VM aveva già ~4 GB di swap in uso da altri processi.

## Regressione M7–M10

Suite storica `tests/`: **1260 passed**, incluso il gate H (`src/` e `inwime_runtime/` invariati), con
`--basetemp` su disco fisico fuori dal repository come in #41. Suite del prodotto `tests_inwime/`:
295 passed, 2 skipped (librerie pacchettizzate assenti nel checkout di sorgente; la CI le esegue).

## Configurazione certificata

- CPU: 12th Gen Intel Core i7-12700H, 20 CPU logiche; WSL2, kernel `6.18.58.1-microsoft-standard-WSL2`.
- Compilatore: GCC 15.2.0 (Ubuntu 15.2.0-16ubuntu1); glibc 2.43 (Ubuntu 2.43-2ubuntu2.7).
- Python 3.14.4; flag di `make ops-kernel` e `make cpu-kernel`; un thread.

## Limiti

- Il piano è fatto una volta, all'avvio: memoria presa in seguito da altri processi non lo aggiorna.
  La riserva copre le allocazioni transitorie di una richiesta (JSON, tokenizzazione, rendering), che
  nessuna arena contabilizza. È un valore configurabile, non misurato richiesta per richiesta.
- Sotto un cgroup, lo spazio libero comprende la cache delle pagine in carico al cgroup, che il kernel
  può recuperare: il piano è prudente.
- Ogni richiesta ha ancora una sessione propria, dimensionata su prompt + limite di token. Il riuso
  della KV tra richieste (slot unico, chiave di compatibilità, Contesto autorizzato) è di #47, che
  userà `extend_to` e la voce `cache` del piano.

## Riproduzione

    make cpu-kernel ops-kernel
    PYTHONPATH=. .venv-product/bin/pytest -q tests_inwime
    export PYTHONPATH=. INWIME_CPU_KERNEL=build/libinwime_cpu.so INWIME_OPS_KERNEL=build/libinwime_ops.so
    .venv-product/bin/python -m tools.additive42_memory plan --output results/issue42/plan.json
    systemd-run --user --scope --quiet --collect -p MemoryMax=1G -p MemorySwapMax=0 -- \
        .venv-product/bin/python -m tools.additive42_memory plan --output results/issue42/plan-cgroup-1g.json
    systemd-run --user --scope --quiet --collect -p MemoryMax=1G -p MemorySwapMax=0 -- \
        .venv-product/bin/python -m tools.additive42_memory memory --capacity 12277 --prompt 64 \
        --output results/issue42/memory-cgroup-1g-c12277-p64.json
    .venv-product/bin/python -m tools.additive42_memory memory --capacity 16384 --prompt 512 \
        --output results/issue42/memory-c16384-p512.json      # e così per gli altri run
    .venv-product/bin/python -m tools.additive42_memory reuse --output results/issue42/reuse.json
